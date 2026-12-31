"""Stage 3 Flow-GRPO RL polish after Phased-DMD2 (following ``gc558`` ``W2-T6 v3``).

Runs online group rollouts (``G`` stochastic flow-SDE trajectories per prompt with ``--min-sde-next-t``), scores each
finished latent clip with multi-objective rewards (sharpness, motion energy, audio vitality, plus optional external
CLIP/CLAP/DINO hooks), normalizes group advantages, and applies a PPO-clipped update at a shared sampled step ``k_sel``
with KL video regularization and ``AudioAnchor`` RMSE against the frozen pre-RL DMD2 checkpoint.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from latentflow.training.dmd2.roles import AdapterRoles
from latentflow.training.dmd2.settings import Clip, Dmd2Settings

REF_HIGH = "ref_high"
REF_LOW = "ref_low"


@dataclass
class GrpoStep:
    step: int
    bank: str
    reward_mean: float
    reward_std: float
    surr_loss: float
    kl_v: float
    audio_anchor_rmse: float
    ratio_mean: float
    clip_frac: float
    gnorm: float
    rewards: dict[str, float] = field(default_factory=dict)


def parse_reward_weights(spec: str) -> dict[str, float]:
    out = {"sharpness": 0.5, "motion": 0.5, "audio_energy": 0.2}
    for part in str(spec or "").replace(";", ",").split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        try:
            out[k.strip().lower()] = float(v.strip())
        except ValueError:
            pass
    return out


@torch.no_grad()
def default_latent_rewards(video_x0: Tensor, audio_x0: Tensor | None) -> dict[str, float]:
    """Fast, zero-dependency latent proxies matching ``gc558`` sharpness + motion + audio vitality signals."""
    v = video_x0.float()
    # Spatial high-frequency sharpness proxy (mean abs spatial gradient)
    dx = (v[..., :, 1:] - v[..., :, :-1]).abs().mean() if v.shape[-1] > 1 else torch.zeros((), device=v.device)
    dy = (v[..., 1:, :] - v[..., :-1, :]).abs().mean() if v.shape[-2] > 1 else torch.zeros((), device=v.device)
    sharp = float(0.5 * (dx + dy))
    # Temporal motion proxy (capped smoothly so flicker is not rewarded)
    if v.ndim >= 4 and v.shape[-3] > 1:
        dt = float((v[:, 1:] - v[:, :-1]).abs().mean())
        motion = min(dt, 1.5)
    else:
        motion = 0.0
    # Audio vitality proxy (penalizes collapsed silence or blowup)
    if audio_x0 is not None and audio_x0.numel() > 0:
        rms = float(audio_x0.float().pow(2).mean().sqrt())
        audio_score = max(0.0, 1.0 - abs(rms - 1.0))
    else:
        audio_score = 0.0
    return {"sharpness": sharp, "motion": motion, "audio_energy": audio_score}


class FlowGrpoPolish:
    """Memory-efficient Flow-GRPO RL polish stage anchored to the frozen Stage-2 DMD2 weights."""

    def __init__(
        self,
        backend: Any,
        roles: AdapterRoles,
        settings: Dmd2Settings,
        banks: tuple[str, ...],
        ref_banks: tuple[str, ...],
        optimizers: dict[str, torch.optim.Optimizer],
        rng: random.Random,
        grad_clip: float = 1.0,
        extra_reward_fn: Callable[[Tensor, Tensor | None, dict], dict[str, float]] | None = None,
    ) -> None:
        self.backend = backend
        self.roles = roles
        self.settings = settings
        self.banks = banks
        self.ref_banks = ref_banks
        self.optimizers = optimizers
        self.rng = rng
        self.grad_clip = grad_clip
        self.extra_reward_fn = extra_reward_fn
        self.streams = backend.few_step_streams()
        self.weights = parse_reward_weights(settings.grpo_reward_weights)

    def _bank_for_time(self, t_v: float) -> tuple[str, str]:
        if len(self.banks) == 1:
            return self.banks[0], self.ref_banks[0]
        if t_v >= self.settings.phase_split_t:
            return self.banks[0], self.ref_banks[0]
        return self.banks[1], self.ref_banks[1]

    def _sde_step(self, x: Tensor, v: Tensor, t_now: float, t_next: float, sde_eta: float = 0.35) -> tuple[Tensor, Tensor, float]:
        """One flow-SDE transition returning ``(x_next, mean_next, sigma_step)``."""
        dt = t_now - t_next
        mean = x - dt * v
        if t_next < self.settings.grpo_min_sde_next_t or dt <= 1e-6:
            return mean, mean, 0.0
        sigma = sde_eta * math.sqrt(max(1e-8, dt * t_next / max(t_now, 1e-4)))
        x_next = mean + sigma * torch.randn_like(x)
        return x_next, mean, sigma

    @staticmethod
    def _gaussian_logprob(x_next: Tensor, mean: Tensor, sigma: float) -> Tensor:
        if sigma <= 1e-8:
            return torch.zeros((), device=x_next.device, dtype=torch.float32)
        return -0.5 * ((x_next.float() - mean.float()) / sigma).pow(2).mean()

    def step(self, step_idx: int, conditioning: dict, clip: Clip) -> GrpoStep:
        s = self.settings
        steps = self.rng.choice(s.steps)
        times = [[stream.level(1.0 - i / steps) for stream in self.streams] for i in range(steps + 1)]
        # Pick a shared k_sel whose next step stays above min_sde_next_t (matches gc558 shared k_sel)
        valid_k = [k for k in range(steps) if times[k + 1][0] >= s.grpo_min_sde_next_t] or [max(0, steps - 2)]
        k_sel = self.rng.choice(valid_k)
        bank, ref_bank = self._bank_for_time(times[k_sel][0])
        group_g = max(2, int(s.grpo_group_size))

        # 1. Collect G stochastic rollouts without autograd, saving state at k_sel
        rollouts: list[dict[str, Any]] = []
        raw_scores: list[float] = []
        reward_accum: dict[str, float] = {}
        for _ in range(group_g):
            parts = self.backend.few_step_noise(clip)
            saved_in = None
            saved_next_v = None
            saved_sigma = 0.0
            saved_logp = 0.0
            for i in range(steps):
                step_bank, _ = self._bank_for_time(times[i][0])
                self.roles.use(step_bank)
                with torch.no_grad():
                    vel = self.backend.few_step_predict(parts, times[i], conditioning, clip)
                if i == k_sel:
                    saved_in = [p.detach().clone() for p in parts]
                    x_next_v, mean_v, sig_v = self._sde_step(parts[0].float(), vel[0].float(), times[i][0], times[i + 1][0])
                    saved_next_v = x_next_v.detach()
                    saved_sigma = sig_v
                    saved_logp = float(self._gaussian_logprob(x_next_v, mean_v, sig_v).item())
                    new_parts = [x_next_v]
                    for x, v, now, after in zip(parts[1:], vel[1:], times[i][1:], times[i + 1][1:]):
                        new_parts.append(x + (after - now) * v.detach().float())
                    parts = new_parts
                else:
                    parts = [
                        x + (after - now) * v.detach().float()
                        for x, v, now, after in zip(parts, vel, times[i], times[i + 1])
                    ]
            x0_v = parts[0]
            x0_a = parts[1] if len(parts) > 1 else None
            rdict = default_latent_rewards(x0_v, x0_a)
            if self.extra_reward_fn is not None:
                rdict.update(self.extra_reward_fn(x0_v, x0_a, conditioning))
            total_r = sum(self.weights.get(k, 0.0) * val for k, val in rdict.items())
            raw_scores.append(total_r)
            for k, val in rdict.items():
                reward_accum[k] = reward_accum.get(k, 0.0) + val / group_g
            rollouts.append({
                "in": saved_in,
                "next_v": saved_next_v,
                "sigma": saved_sigma,
                "logp_old": saved_logp,
            })

        r_tensor = torch.tensor(raw_scores, dtype=torch.float32)
        r_mean = float(r_tensor.mean().item())
        r_std = float(r_tensor.std(unbiased=False).item())
        advs = [(r - r_mean) / max(r_std, 1e-4) for r in raw_scores]

        # 2. PPO clipped surrogate + KL anchor + AudioAnchor at k_sel
        opt = self.optimizers[bank]
        for group in opt.param_groups:
            group["lr"] = s.grpo_lr
        opt.zero_grad(set_to_none=True)

        eps_clip = 0.2
        surr_total = 0.0
        kl_total = 0.0
        anchor_total = 0.0
        ratios: list[float] = []
        clipped = 0

        for item, adv in zip(rollouts, advs):
            self.roles.use(ref_bank)
            with torch.no_grad():
                ref_vel = self.backend.few_step_predict(item["in"], times[k_sel], conditioning, clip)

            self.roles.use(bank)
            with torch.enable_grad():
                vel = self.backend.few_step_predict(item["in"], times[k_sel], conditioning, clip)
                dt_v = times[k_sel][0] - times[k_sel + 1][0]
                mean_v = item["in"][0].float() - dt_v * vel[0].float()
                logp_new = self._gaussian_logprob(item["next_v"], mean_v, item["sigma"])
                ratio = torch.exp((logp_new - item["logp_old"]).clamp(-5.0, 5.0))
                unclipped = ratio * adv
                clipped_obj = ratio.clamp(1.0 - eps_clip, 1.0 + eps_clip) * adv
                surr = -torch.minimum(unclipped, clipped_obj)
                kl_v = F.mse_loss(vel[0].float(), ref_vel[0].detach().float())
                loss = (surr + s.grpo_kl_weight * kl_v) / group_g
                if len(vel) > 1 and vel[1].numel() > 0:
                    a_mse = F.mse_loss(vel[1].float(), ref_vel[1].detach().float())
                    anchor_w = s.audio_anchor_weight if s.audio_anchor_weight > 0 else 1.0
                    loss = loss + (anchor_w * a_mse) / group_g
                    anchor_total += float(a_mse.detach().item()) / group_g
                loss.backward()
                surr_total += float(surr.detach().item()) / group_g
                kl_total += float(kl_v.detach().item()) / group_g
                rv = float(ratio.detach().item())
                ratios.append(rv)
                if abs(rv - 1.0) > eps_clip:
                    clipped += 1

        gnorm = float(torch.nn.utils.clip_grad_norm_(self.roles.parameters(bank), self.grad_clip))
        opt.step()

        return GrpoStep(
            step=step_idx + 1,
            bank=bank,
            reward_mean=r_mean,
            reward_std=r_std,
            surr_loss=surr_total,
            kl_v=kl_total,
            audio_anchor_rmse=math.sqrt(max(0.0, anchor_total)),
            ratio_mean=sum(ratios) / max(1, len(ratios)),
            clip_frac=clipped / max(1, len(ratios)),
            gnorm=gnorm,
            rewards=reward_accum,
        )
