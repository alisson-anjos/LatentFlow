"""The mathematics of DMD2 and F1 Phased-DMD2 + Video-Only Critic GAN + AudioAnchor.

Supports both:
- Classic single-bank DMD2 (Yin et al., "Improved Distribution Matching Distillation for Fast Image Synthesis").
- F1-style Phased-DMD2 (following ``gc558/MAGI-2-preview-F1-Distill-RL-LoRAs``):
  - Two specialized student banks: ``student_high`` (``t >= phase_split_t``) and ``student_low`` (``t < phase_split_t``).
  - ``AudioAnchor`` MSE regularizer anchoring student audio velocity to the frozen teacher at ``learn_at``.
  - Video-Only Critic GAN via VJP-decoupled adversarial gradients (``adv_vjp_norm_v > 0``, ``adv_vjp_norm_a == 0.0``)
    reusing pooled middle-layer video features from the critic forward pass with zero nested autograd VRAM overhead.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F

from latentflow.training.dmd2.critic import TeacherPair, VideoCriticHead, extract_pair_tensors, video_shape
from latentflow.training.dmd2.roles import AdapterRoles
from latentflow.training.dmd2.settings import Clip, Dmd2Settings, step_levels

GENERATOR, FAKE, AVERAGE = "generator", "fake", "average"
GENERATOR_HIGH, GENERATOR_LOW = "student_high", "student_low"
AVERAGE_HIGH, AVERAGE_LOW = "average_high", "average_low"


@dataclass
class Round:
    """What one round measured, per stream."""

    fake_loss: dict[str, float] = field(default_factory=dict)
    difference: dict[str, float] = field(default_factory=dict)  # between the teacher's and the fake score's clip
    fake_grad: float = 0.0
    generator_grad: float = 0.0
    steps: int = 0
    clip: str = ""
    active_bank: str = GENERATOR
    task_type: str = "t2av"
    audio_anchor_mse: float = 0.0
    disc_loss_real: float = 0.0
    disc_loss_fake: float = 0.0
    logit_real: float = 0.0
    logit_fake: float = 0.0
    gen_adv_loss: float = 0.0
    adv_vjp_norm_v: float = 0.0
    adv_vjp_norm_a: float = 0.0


class Dmd2Objective:
    def __init__(
        self,
        backend: Any,
        roles: AdapterRoles,
        settings: Dmd2Settings,
        generator_optimizer: torch.optim.Optimizer | dict[str, torch.optim.Optimizer] | None,
        fake_optimizer: torch.optim.Optimizer,
        rng: random.Random,
        grad_clip: float = 1.0,
        stage: Callable[[str], None] = lambda name: None,
        critic_head: VideoCriticHead | None = None,
        critic_head_optimizer: torch.optim.Optimizer | None = None,
        real_pairs: list[TeacherPair] | None = None,
    ) -> None:
        self.backend, self.roles, self.settings, self.rng, self.stage = backend, roles, settings, rng, stage
        self.fake_optimizer, self.grad_clip = fake_optimizer, grad_clip
        if isinstance(generator_optimizer, dict):
            self.generator_optimizers = generator_optimizer
        elif generator_optimizer is not None:
            self.generator_optimizers = {GENERATOR: generator_optimizer}
        else:
            self.generator_optimizers = {}
        self.critic_head = critic_head
        self.critic_head_optimizer = critic_head_optimizer
        self.real_pairs = real_pairs or []
        self._pair_shapes: dict[tuple[int, ...], list] | None = None
        self.streams = backend.few_step_streams()

    def _bank_for_time(self, t_video: float) -> str:
        if not self.settings.phased:
            return GENERATOR
        return GENERATOR_HIGH if t_video >= self.settings.phase_split_t else GENERATOR_LOW

    def _noise_levels(self) -> list[float]:
        s = self.settings
        if s.even_share > 0 and self.rng.random() < s.even_share:
            u = self.streams[0].position(self.rng.uniform(0.04, 0.95))  # even in the noise that the first stream sees
        else:
            u = self.rng.uniform(s.noise_min, s.noise_max)
        return [stream.level(u) for stream in self.streams]

    def _rollout(
        self,
        conditioning: dict,
        clip: Clip,
        steps: int,
        learn_at: int | None,
        first_frame: torch.Tensor | None = None,
        start: tuple[int, list[torch.Tensor]] | None = None,
    ):
        """The generator's clip, and the bank, inputs and times of the step ``learn_at``. No graph is kept: that prediction
        runs again in the generator update, because a graph takes tens of GB of RAM and the critic needs its own.

        ``start``: (step, clean clip). The generator then only finishes that clip, from its noise at that step."""
        parts = self.backend.few_step_noise(clip)
        if first_frame is not None and parts[0].ndim >= 4 and parts[0].shape[1] > 1:
            parts[0] = parts[0].clone()
            parts[0][:, :1] = first_frame.to(parts[0].device, dtype=parts[0].dtype)
        times = step_levels(steps, self.streams, self.settings.levels)
        begin = 0
        if start is not None:
            begin, known = start
            if [x.shape for x in known] != [x.shape for x in parts]:
                raise ValueError(f"DMD2: a real clip of {clip} needs latents of {[tuple(x.shape) for x in parts]}, "
                                 f"its file has {[tuple(x.shape) for x in known]}.")
            parts = [(1.0 - t) * x.float() + t * noise for x, noise, t in zip(known, parts, times[begin])]
        learn_bank = GENERATOR_HIGH if self.settings.phased else GENERATOR
        learn_inputs = None
        learn_times = None
        for i in range(begin, steps):
            bank = self._bank_for_time(times[i][0])
            self.roles.use(bank)
            with torch.no_grad():
                velocity = self.backend.few_step_predict(parts, times[i], conditioning, clip)
            if i == learn_at:
                learn_bank = bank
                learn_inputs = [p.detach() for p in parts]
                learn_times = times[i]
            parts = [x + (after - now) * v.detach().float() for x, v, now, after in zip(parts, velocity, times[i], times[i + 1])]
            if first_frame is not None and parts[0].ndim >= 4 and parts[0].shape[1] > 1:
                parts[0][:, :1] = first_frame.to(parts[0].device, dtype=parts[0].dtype)
        return parts, learn_bank, learn_inputs, learn_times

    def _video_features(self, noisy: list[torch.Tensor], levels: list[float], conditioning: dict, clip: Clip) -> torch.Tensor:
        alone = getattr(self.backend, "few_step_video_features", None)
        if alone is not None:
            return alone(noisy, levels, conditioning, clip)
        return self.backend.few_step_predict_with_video_features(noisy, levels, conditioning, clip)[1]

    def _can_use_video_gan(self) -> bool:
        return (
            self.settings.video_gan_weight > 0.0
            and self.critic_head is not None
            and hasattr(self.backend, "few_step_predict_with_video_features")
        )

    def _learn_step(self, steps: int, begin: int) -> int:
        """The step of the clip that teaches the student, only from the phase that learns."""
        phase = self.settings.learn_phase
        if not self.settings.phased or phase == "both":
            return self.rng.randrange(begin, steps)
        wanted = GENERATOR_HIGH if phase == "high" else GENERATOR_LOW
        times = step_levels(steps, self.streams, self.settings.levels)
        found = [i for i in range(begin, steps) if self._bank_for_time(times[i][0]) == wanted]
        if not found:
            raise ValueError(f"DMD2: a clip of {steps} steps has no step for the '{phase}' phase.")
        return self.rng.choice(found)

    def _real_start_step(self, steps: int) -> int | None:
        """A late step, where the noise still shows the clip: below the phase split, and never the first one."""
        times = step_levels(steps, self.streams, self.settings.levels)
        late = [i for i in range(1, steps) if times[i][0] < self.settings.phase_split_t]
        return self.rng.choice(late) if late else None

    def _pairs_by_shape(self) -> dict[tuple[int, ...], list]:
        """The examples of each size and length, so that every clip format can have its own."""
        if self._pair_shapes is None:
            self._pair_shapes = {}
            for pair in self.real_pairs:
                self._pair_shapes.setdefault(video_shape(pair), []).append(pair)
        return self._pair_shapes

    @staticmethod
    def _same_format(clean: list[torch.Tensor], real_sample: dict[str, Any] | None) -> bool:
        """The critic head may only compare clips of one size and length: otherwise it tells them apart by the format
        and its gradient says nothing about quality."""
        return real_sample is not None and real_sample["x0_v"].shape == clean[0].shape

    def _fake_update(
        self,
        clean: list[torch.Tensor],
        conditioning: dict,
        clip: Clip,
        result: Round,
        real_sample: dict[str, Any] | None = None,
    ):
        levels = self._noise_levels()
        noise = [torch.randn_like(x) for x in clean]
        noisy = [(1.0 - t) * x + t * e for x, e, t in zip(clean, noise, levels)]
        self.roles.use(FAKE)
        self.fake_optimizer.zero_grad(set_to_none=True)
        use_gan = self._can_use_video_gan() and self._same_format(clean, real_sample)
        if use_gan and self.critic_head_optimizer is not None:
            self.critic_head_optimizer.zero_grad(set_to_none=True)
            for p in self.critic_head.parameters():
                p.requires_grad_(True)

        with torch.enable_grad():
            if use_gan:
                velocity, fake_feat = self.backend.few_step_predict_with_video_features(noisy, levels, conditioning, clip)
            else:
                velocity = self.backend.few_step_predict(noisy, levels, conditioning, clip)
                fake_feat = None
            losses = [F.mse_loss(v.float(), e - x) for v, e, x in zip(velocity, noise, clean) if x.numel()]
            total_loss = sum(losses)

            if use_gan and fake_feat is not None and real_sample is not None:
                logit_fake = self.critic_head(fake_feat)
                disc_fake = F.softplus(logit_fake).mean()
                # its graph is freed before the one of the real clip is built: the gradients add up to the same
                (total_loss + 0.5 * disc_fake).backward()
                # Also score real/teacher x0 through the video-only discriminator head
                r_x0_v, r_x0_a = real_sample["x0_v"], real_sample["x0_a"]
                r_clean = [r_x0_v, r_x0_a] if len(self.streams) > 1 else [r_x0_v]
                r_noise = [torch.randn_like(x) for x in r_clean]
                r_noisy = [(1.0 - t) * x + t * e for x, e, t in zip(r_clean, r_noise, levels)]
                _, r_t, r_h, r_w = r_x0_v.shape
                r_clip = Clip(r_w * 16, r_h * 16, max(0.1, (4 * r_t - 3) / max(real_sample["fps"], 1.0)), real_sample["fps"])
                real_feat = self._video_features(r_noisy, levels, {"embeds": real_sample["text"]}, r_clip)
                logit_real = self.critic_head(real_feat)
                disc_real = F.softplus(-logit_real).mean()
                (0.5 * disc_real).backward()
                n_u = float(self.settings.fake_updates)
                result.disc_loss_fake += float(disc_fake.detach()) / n_u
                result.disc_loss_real += float(disc_real.detach()) / n_u
                result.logit_fake += float(logit_fake.detach().mean()) / n_u
                result.logit_real += float(logit_real.detach().mean()) / n_u
            else:
                total_loss.backward()

        result.fake_grad += float(torch.nn.utils.clip_grad_norm_(self.roles.parameters(FAKE), 1.0)) / self.settings.fake_updates
        self.fake_optimizer.step()
        if use_gan and self.critic_head_optimizer is not None:
            torch.nn.utils.clip_grad_norm_(self.critic_head.parameters(), 1.0)
            self.critic_head_optimizer.step()

        for stream, loss in zip([s for s, x in zip(self.streams, clean) if x.numel()], losses):
            result.fake_loss[stream.name] = result.fake_loss.get(stream.name, 0.0) + float(loss.detach()) / self.settings.fake_updates
        return noisy, levels, [v.detach().float() for v in velocity]

    def _video_gan_vjp(
        self,
        clean: list[torch.Tensor],
        levels: list[float],
        conditioning: dict,
        clip: Clip,
        result: Round,
        real_sample: dict[str, Any] | None = None,
    ) -> torch.Tensor | None:
        """Compute exact VJP ``d(gen_adv_loss)/d(clean_video)`` with zero nested autograd VRAM & zero audio grad."""
        if not self._can_use_video_gan() or not self._same_format(clean, real_sample):
            return None
        assert self.critic_head is not None
        for p in self.critic_head.parameters():
            p.requires_grad_(False)
        self.roles.use(FAKE)
        x0_v_var = clean[0].detach().float().requires_grad_(True)
        eps_v = torch.randn_like(x0_v_var)
        noisy_v = (1.0 - levels[0]) * x0_v_var + levels[0] * eps_v
        noisy_list = [noisy_v]
        if len(clean) > 1:
            eps_a = torch.randn_like(clean[1])
            noisy_list.append(((1.0 - levels[1]) * clean[1].detach() + levels[1] * eps_a).detach())
        with torch.enable_grad():
            fake_feat = self._video_features(noisy_list, levels, conditioning, clip)
            gen_adv = F.softplus(-self.critic_head(fake_feat)).mean()
            adv_grad_v = torch.autograd.grad(gen_adv, x0_v_var, retain_graph=False, create_graph=False)[0]
        result.gen_adv_loss = float(gen_adv.detach())
        result.adv_vjp_norm_v = float(adv_grad_v.detach().norm())
        result.adv_vjp_norm_a = 0.0  # strictly video-only GAN
        return adv_grad_v.detach()

    def _generator_update(
        self,
        clean: list[torch.Tensor],
        learn_bank: str,
        learn_inputs: list[torch.Tensor],
        learn_times: list[float],
        noisy: list[torch.Tensor],
        levels: list[float],
        fake: list[torch.Tensor],
        conditioning: dict,
        clip: Clip,
        steps: int,
        result: Round,
        real_sample: dict[str, Any] | None = None,
    ) -> None:
        self.roles.use(None)
        with torch.no_grad():
            teacher = self.backend.few_step_predict(noisy, levels, conditioning, clip)
            anchor_audio_teacher = None
            if (
                self.settings.audio_anchor_weight > 0.0
                and len(self.streams) > 1
                and clean[1].numel() > 0
            ):
                anchor_pred = self.backend.few_step_predict(learn_inputs, learn_times, conditioning, clip)
                anchor_audio_teacher = anchor_pred[1].detach().float()

        adv_grad_v = self._video_gan_vjp(clean, levels, conditioning, clip, result, real_sample)

        self.roles.use(learn_bank)  # also for the backward pass, which runs the layers again
        with torch.enable_grad():
            kept = self.backend.few_step_predict(learn_inputs, learn_times, conditioning, clip)

        total: torch.Tensor | float = 0.0
        for idx, (stream, x0, v, x, t, seen_fake, seen_real) in enumerate(zip(self.streams, clean, kept, noisy, levels, fake, teacher)):
            if not x0.numel():
                continue
            real, fake_clip = x - t * seen_real.float(), x - t * seen_fake
            scale = (x0 - real).abs().mean().clamp(min=0.05)
            push = ((fake_clip - real) / scale).clamp(-self.settings.clamp, self.settings.clamp)
            result.difference[stream.name] = float((real - fake_clip).norm() / real.norm().clamp_min(1e-6))
            # A step moves the clip by a negative multiple of the velocity. Its real size differs 20 times between the
            # steps, and the early ones would learn nothing: every step counts the same instead.
            weight = self.settings.sound_weight if stream.is_sound else 1.0
            if stream.is_sound and result.task_type == "real_start":
                continue  # the sound of stock footage teaches nothing about speech
            total = total + weight * (-1.0 / steps) * (v.float() * push).mean()

            # Video-only adversarial VJP (never applied to audio!)
            if idx == 0 and adv_grad_v is not None:
                adv_scale = adv_grad_v.abs().mean().clamp(min=1e-4)
                adv_push = (adv_grad_v / adv_scale).clamp(-self.settings.clamp, self.settings.clamp)
                total = total + self.settings.video_gan_weight * (-1.0 / steps) * (v.float() * adv_push).mean()

            # AudioAnchor MSE against frozen teacher velocity at the exact same rollout step
            if stream.is_sound and anchor_audio_teacher is not None:
                a_mse = F.mse_loss(v.float(), anchor_audio_teacher)
                result.audio_anchor_mse = float(a_mse.detach())
                total = total + self.settings.audio_anchor_weight * a_mse

        opt = self.generator_optimizers[learn_bank]
        opt.zero_grad(set_to_none=True)
        total.backward()
        result.generator_grad = float(torch.nn.utils.clip_grad_norm_(self.roles.parameters(learn_bank), self.grad_clip))
        opt.step()

    def round(self, conditioning: dict, clip: Clip, update_generator: bool) -> Round:
        """One clip of the generator, the fake score's updates on it and, if asked, one update of the generator."""
        steps = self.rng.choice(self.settings.steps)
        result = Round(steps=steps, clip=str(clip))

        real_sample = None
        first_frame = None
        if self.real_pairs:
            device = getattr(self.backend, "device", torch.device("cpu"))
            if self._can_use_video_gan() or (self.settings.i2v_ratio > 0 and self.rng.random() < self.settings.i2v_ratio):
                real_sample = extract_pair_tensors(self.rng.choice(self.real_pairs), device)
                if self.settings.i2v_ratio > 0 and self.rng.random() < self.settings.i2v_ratio and real_sample["x0_v"].shape[1] > 1:
                    first_frame = real_sample["x0_v"][:, :1]
                    conditioning = {"embeds": real_sample["text"]}
                    _, r_t, r_h, r_w = real_sample["x0_v"].shape
                    clip = Clip(r_w * 16, r_h * 16, max(0.1, (4 * r_t - 3) / max(real_sample["fps"], 1.0)), real_sample["fps"])
                    result.clip = str(clip)
                    result.task_type = "i2v"

        start = None
        if update_generator and first_frame is None and self.real_pairs and self.settings.real_start_ratio > 0:
            if self.rng.random() < self.settings.real_start_ratio:
                sample = extract_pair_tensors(self.rng.choice(self.real_pairs), getattr(self.backend, "device", torch.device("cpu")))
                begin = self._real_start_step(steps)
                if begin is not None and sample["x0_a"].numel():
                    real_sample, conditioning = sample, {"embeds": sample["text"]}
                    _, r_t, r_h, r_w = sample["x0_v"].shape
                    clip = Clip(r_w * 16, r_h * 16, max(0.1, (4 * r_t - 3) / max(sample["fps"], 1.0)), sample["fps"])
                    start = (begin, [sample["x0_v"], sample["x0_a"]][: len(self.streams)])
                    result.clip, result.task_type = str(clip), "real_start"

        self.stage("sample")
        learn_at = self._learn_step(steps, start[0] if start else 0) if update_generator else None
        clean, learn_bank, learn_inputs, learn_times = self._rollout(conditioning, clip, steps, learn_at, first_frame=first_frame, start=start)
        result.active_bank = learn_bank
        if real_sample is not None and first_frame is None and not self._same_format(clean, real_sample):
            matching = self._pairs_by_shape().get(tuple(clean[0].shape))
            if matching:
                real_sample = extract_pair_tensors(self.rng.choice(matching), clean[0].device)
        self.stage("forward")
        for _ in range(self.settings.fake_updates):
            noisy, levels, fake = self._fake_update(clean, conditioning, clip, result, real_sample=real_sample)
        if update_generator:
            self.stage("loss")
            self._generator_update(
                clean, learn_bank, learn_inputs, learn_times, noisy, levels, fake, conditioning, clip, steps, result,
                real_sample,
            )
        return result
