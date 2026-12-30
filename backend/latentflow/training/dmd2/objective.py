"""The mathematics of DMD2 (Yin et al., "Improved Distribution Matching Distillation for Fast Image Synthesis").

The generator (the LoRA being trained) makes a clip from noise in K steps. The clip is noised again, and two models say
what they see in it: the frozen base model (the teacher) and the fake score, a second LoRA that keeps learning what the
generator makes. Their difference tells the generator where its clips differ from the teacher's.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F

from latentflow.training.dmd2.roles import AdapterRoles
from latentflow.training.dmd2.settings import Clip, Dmd2Settings

GENERATOR, FAKE, AVERAGE = "generator", "fake", "average"


@dataclass
class Round:
    """What one round measured, per stream."""

    fake_loss: dict[str, float] = field(default_factory=dict)
    difference: dict[str, float] = field(default_factory=dict)  # between the teacher's and the fake score's clip
    fake_grad: float = 0.0
    generator_grad: float = 0.0
    steps: int = 0
    clip: str = ""


class Dmd2Objective:
    def __init__(self, backend: Any, roles: AdapterRoles, settings: Dmd2Settings, generator_optimizer: torch.optim.Optimizer | None,
                 fake_optimizer: torch.optim.Optimizer, rng: random.Random, grad_clip: float = 1.0,
                 stage: Callable[[str], None] = lambda name: None) -> None:
        self.backend, self.roles, self.settings, self.rng, self.stage = backend, roles, settings, rng, stage
        self.generator_optimizer, self.fake_optimizer, self.grad_clip = generator_optimizer, fake_optimizer, grad_clip
        self.streams = backend.few_step_streams()

    def _noise_levels(self) -> list[float]:
        s = self.settings
        if s.even_share > 0 and self.rng.random() < s.even_share:
            u = self.streams[0].position(self.rng.uniform(0.04, 0.95))  # even in the noise that the first stream sees
        else:
            u = self.rng.uniform(s.noise_min, s.noise_max)
        return [stream.level(u) for stream in self.streams]

    def _rollout(self, conditioning: dict, clip: Clip, steps: int, learn_at: int | None):
        """The generator's clip, and its prediction at step ``learn_at`` with the graph that the update needs."""
        parts, kept = self.backend.few_step_noise(clip), None
        times = [[stream.level(1.0 - i / steps) for stream in self.streams] for i in range(steps + 1)]
        self.roles.use(GENERATOR)
        for i in range(steps):
            with torch.set_grad_enabled(i == learn_at):
                velocity = self.backend.few_step_predict(parts, times[i], conditioning, clip)
            if i == learn_at:
                kept = velocity
            parts = [x + (after - now) * v.detach().float() for x, v, now, after in zip(parts, velocity, times[i], times[i + 1])]
        return parts, kept

    def _fake_update(self, clean: list[torch.Tensor], conditioning: dict, clip: Clip, result: Round):
        levels = self._noise_levels()
        noise = [torch.randn_like(x) for x in clean]
        noisy = [(1.0 - t) * x + t * e for x, e, t in zip(clean, noise, levels)]
        self.roles.use(FAKE)
        self.fake_optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            velocity = self.backend.few_step_predict(noisy, levels, conditioning, clip)
            losses = [F.mse_loss(v.float(), e - x) for v, e, x in zip(velocity, noise, clean) if x.numel()]
            sum(losses).backward()
        result.fake_grad += float(torch.nn.utils.clip_grad_norm_(self.roles.parameters(FAKE), 1.0)) / self.settings.fake_updates
        self.fake_optimizer.step()
        for stream, loss in zip([s for s, x in zip(self.streams, clean) if x.numel()], losses):
            result.fake_loss[stream.name] = result.fake_loss.get(stream.name, 0.0) + float(loss.detach()) / self.settings.fake_updates
        return noisy, levels, [v.detach().float() for v in velocity]

    def _generator_update(self, clean, kept, noisy, levels, fake, conditioning: dict, clip: Clip, steps: int, result: Round) -> None:
        self.roles.use(None)
        with torch.no_grad():
            teacher = self.backend.few_step_predict(noisy, levels, conditioning, clip)
        total = 0.0
        for stream, x0, v, x, t, seen_fake, seen_real in zip(self.streams, clean, kept, noisy, levels, fake, teacher):
            if not x0.numel():
                continue
            real, fake_clip = x - t * seen_real.float(), x - t * seen_fake
            scale = (x0 - real).abs().mean().clamp(min=0.05)
            push = ((fake_clip - real) / scale).clamp(-self.settings.clamp, self.settings.clamp)
            result.difference[stream.name] = float((real - fake_clip).norm() / real.norm().clamp_min(1e-6))
            # A step moves the clip by a negative multiple of the velocity. Its real size differs 20 times between the
            # steps, and the early ones would learn nothing: every step counts the same instead.
            weight = self.settings.sound_weight if stream.is_sound else 1.0
            total = total + weight * (-1.0 / steps) * (v.float() * push).mean()
        self.roles.use(GENERATOR)  # the backward pass runs the layers again
        self.generator_optimizer.zero_grad(set_to_none=True)
        total.backward()
        result.generator_grad = float(torch.nn.utils.clip_grad_norm_(self.roles.parameters(GENERATOR), self.grad_clip))
        self.generator_optimizer.step()

    def round(self, conditioning: dict, clip: Clip, update_generator: bool) -> Round:
        """One clip of the generator, the fake score's updates on it and, if asked, one update of the generator."""
        steps = self.rng.choice(self.settings.steps)
        result = Round(steps=steps, clip=str(clip))
        self.stage("sample")
        clean, kept = self._rollout(conditioning, clip, steps, self.rng.randrange(steps) if update_generator else None)
        self.stage("forward")
        for _ in range(self.settings.fake_updates):
            noisy, levels, fake = self._fake_update(clean, conditioning, clip, result)
        if update_generator:
            self.stage("loss")
            self._generator_update(clean, kept, noisy, levels, fake, conditioning, clip, steps, result)
        return result
