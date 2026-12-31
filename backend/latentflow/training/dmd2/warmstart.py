"""Stage 1 ODE / Reflow Warm-Start before Phased-DMD2 (following ``gc558`` ``base_w1t6b_warmstart_r128``).

Trains ``student_high`` and ``student_low`` (or single ``generator``) on coupled teacher trajectories (with exact ODE
knots when available, or straight-line Reflow pairs ``x1 -> x0``) so the student already produces coherent 4-step
video + audio before DMD2 distribution matching begins.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F

from latentflow.training.dmd2.critic import TeacherPair, extract_pair_tensors
from latentflow.training.dmd2.roles import AdapterRoles
from latentflow.training.dmd2.settings import Clip, Dmd2Settings


@dataclass
class WarmStartStep:
    step: int
    bank: str
    task_type: str
    t: float
    lr: float
    loss_video: float
    loss_audio: float
    gnorm: float
    used_knots: bool


class OdeWarmStart:
    """Supervised ODE-knot / Reflow warm-start stage for single-bank or 2-phase student LoRAs."""

    def __init__(
        self,
        backend: Any,
        roles: AdapterRoles,
        settings: Dmd2Settings,
        banks: tuple[str, ...],
        optimizers: dict[str, torch.optim.Optimizer],
        rng: random.Random,
        grad_clip: float = 1.0,
        stage: Callable[[str], None] = lambda _name: None,
    ) -> None:
        self.backend = backend
        self.roles = roles
        self.settings = settings
        self.banks = banks
        self.optimizers = optimizers
        self.rng = rng
        self.grad_clip = grad_clip
        self.stage = stage
        self.streams = backend.few_step_streams()

    def _lr_for_step(self, step: int, total: int) -> float:
        warmup_n = max(1, min(50, total // 5))
        frac = min(1.0, (step + 1) / float(warmup_n))
        return self.settings.warmstart_lr * max(0.02, frac)

    def _sample_t(self, bank_idx: int) -> float:
        """Sample video noise level ``t`` inside the bank's phase interval (high vs low)."""
        if len(self.banks) == 1:
            u = self.rng.uniform(0.04, 0.98)
            return self.streams[0].level(u)
        split = self.settings.phase_split_t
        if bank_idx == 0:
            # High-noise phase: [split, 0.995]
            return self.rng.uniform(split, 0.995)
        # Low-noise phase: [0.045, split)
        return self.rng.uniform(0.045, max(0.05, split - 1e-3))

    def step(self, step_idx: int, total_steps: int, pair: TeacherPair) -> WarmStartStep:
        device = getattr(self.backend, "device", torch.device("cpu"))
        data = extract_pair_tensors(pair, device)
        x0_v, x0_a = data["x0_v"], data["x0_a"]
        x1_v, x1_a = data["x1_v"], data["x1_a"]
        knots_v, knots_a, knots_t = data["knots_v"], data["knots_a"], data["knots_t"]
        fps = data["fps"]

        bank_idx = step_idx % len(self.banks)
        bank = self.banks[bank_idx]
        lr = self._lr_for_step(step_idx, total_steps)
        opt = self.optimizers[bank]
        for group in opt.param_groups:
            group["lr"] = lr

        is_i2v = self.settings.i2v_ratio > 0 and self.rng.random() < self.settings.i2v_ratio and x0_v.shape[1] > 1
        task_type = "i2v" if is_i2v else "t2av"

        used_knots = False
        if knots_v is not None and knots_t is not None and len(knots_t) >= 2:
            # Exact ODE chord target between consecutive knots (matches gc558 used_knots=True)
            candidates = list(range(len(knots_t) - 1))
            if len(self.banks) == 2:
                split = self.settings.phase_split_t
                filtered = [
                    k for k in candidates
                    if (float(knots_t[k]) >= split if bank_idx == 0 else float(knots_t[k]) < split)
                ]
                if filtered:
                    candidates = filtered
            k = self.rng.choice(candidates)
            t_v = float(knots_t[k])
            t_next = float(knots_t[k + 1])
            dt = max(1e-4, t_v - t_next)
            noisy_v = knots_v[k]
            target_v = (knots_v[k] - knots_v[k + 1]) / dt
            u = self.streams[0].position(min(max(t_v, 1e-4), 0.9999))
            t_a = self.streams[1].level(u) if len(self.streams) > 1 else t_v
            if knots_a is not None and len(knots_a) > k + 1 and knots_a.shape[-2] > 0:
                u_next = self.streams[0].position(min(max(t_next, 0.0), 0.9999))
                t_a_next = self.streams[1].level(u_next) if len(self.streams) > 1 else t_next
                dt_a = max(1e-4, t_a - t_a_next)
                noisy_a = knots_a[k]
                target_a = (knots_a[k] - knots_a[k + 1]) / dt_a
            else:
                noisy_a = (1.0 - t_a) * x0_a + t_a * x1_a
                target_a = x1_a - x0_a
            used_knots = True
        else:
            t_v = self._sample_t(bank_idx)
            u = self.streams[0].position(min(max(t_v, 1e-4), 0.9999))
            t_a = self.streams[1].level(u) if len(self.streams) > 1 else t_v
            noisy_v = (1.0 - t_v) * x0_v + t_v * x1_v
            target_v = x1_v - x0_v
            noisy_a = (1.0 - t_a) * x0_a + t_a * x1_a
            target_a = x1_a - x0_a

        if is_i2v:
            noisy_v = noisy_v.clone()
            noisy_v[:, :1] = x0_v[:, :1]

        _, t_lat, h_lat, w_lat = x0_v.shape
        clip = Clip(w_lat * 16, h_lat * 16, max(0.1, (4 * t_lat - 3) / max(fps, 1.0)), fps)
        cond = {"embeds": data["text"]}
        times = [t_v, t_a] if len(self.streams) > 1 else [t_v]
        inputs = [noisy_v, noisy_a] if len(self.streams) > 1 else [noisy_v]

        self.roles.use(bank)
        opt.zero_grad(set_to_none=True)
        self.stage("forward")
        with torch.enable_grad():
            preds = self.backend.few_step_predict(inputs, times, cond, clip)
            self.stage("loss")
            pred_v = preds[0].float()
            if is_i2v:
                loss_v = F.mse_loss(pred_v[:, 1:], target_v[:, 1:])
            else:
                loss_v = F.mse_loss(pred_v, target_v)
            if len(preds) > 1 and x0_a.numel() > 0:
                loss_a = F.mse_loss(preds[1].float(), target_a)
                total = loss_v + self.settings.sound_weight * loss_a
            else:
                loss_a = torch.zeros((), device=pred_v.device)
                total = loss_v
            self.stage("backward")
            total.backward()

        self.stage("optimize")
        gnorm = float(torch.nn.utils.clip_grad_norm_(self.roles.parameters(bank), self.grad_clip))
        opt.step()
        return WarmStartStep(
            step=step_idx + 1,
            bank=bank,
            task_type=task_type,
            t=t_v,
            lr=lr,
            loss_video=float(loss_v.detach()),
            loss_audio=float(loss_a.detach()),
            gnorm=gnorm,
            used_knots=used_knots,
        )
