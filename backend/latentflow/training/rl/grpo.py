"""Group relative policy optimisation for flow models (the Flow-GRPO idea), independent of the model.

Sampling is made stochastic: every transition keeps the clean estimate and replaces a part ``eta`` of the
predicted noise with fresh noise, which leaves the distribution of each noise level intact. The samples of one
group share a prompt; each one's advantage is its reward relative to the group. The policy loss raises the
likelihood of the transitions of above average samples (clipped, as in PPO), and a KL term keeps the step
means close to those of the frozen base model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch
from torch import Tensor

#: velocity (towards the noise) of a latent at a noise level
Velocity = Callable[[Tensor, float], Tensor]


@dataclass
class Transition:
    state: Tensor
    following: Tensor
    level: float
    next_level: float
    spread: float  # standard deviation of the draw
    log_probability: float


def _log_probability(sample: Tensor, mean: Tensor, spread: float) -> Tensor:
    """Per element average, so that the scale does not depend on the picture size."""
    return -((sample - mean) ** 2).mean() / (2.0 * spread**2)


def transition_mean(latent: Tensor, velocity: Tensor, level: float, following: float, eta: float) -> Tensor:
    """With ``eta`` 0 this is exactly the Euler step."""
    clean = latent - level * velocity
    noise = latent + (1.0 - level) * velocity
    return (1.0 - following) * clean + following * (1.0 - eta**2) ** 0.5 * noise


def rollout(velocity: Velocity, noise: Tensor, levels: Sequence[float], eta: float,
            generator: torch.Generator) -> tuple[Tensor, list[Transition]]:
    """Sample from ``noise`` down ``levels`` (ending at 0). The last step is deterministic and not recorded."""
    latent = noise
    steps: list[Transition] = []
    pairs = list(zip(levels[:-1], levels[1:]))
    for index, (level, following) in enumerate(pairs):
        predicted = velocity(latent, level)
        if index == len(pairs) - 1:
            return latent + (following - level) * predicted, steps
        mean = transition_mean(latent, predicted, level, following, eta)
        spread = eta * following
        draw = mean + spread * torch.randn(mean.shape, generator=generator).to(mean)
        steps.append(Transition(latent, draw, level, following, spread, float(_log_probability(draw, mean, spread))))
        latent = draw
    return latent, steps


def advantages(rewards: Sequence[float]) -> list[float]:
    """Rewards relative to the group, in standard deviations; zeros when every sample scored the same."""
    values = torch.tensor(list(rewards), dtype=torch.float64)
    spread = float(values.std(unbiased=False))
    if spread < 1e-6:
        return [0.0] * len(rewards)
    return ((values - values.mean()) / spread).tolist()


def policy_loss(velocity: Velocity, base_velocity: Velocity, step: Transition, advantage: float, eta: float,
                clip: float = 0.2) -> tuple[Tensor, Tensor]:
    """(clipped policy loss, KL to the base model) of one recorded transition."""
    mean = transition_mean(step.state, velocity(step.state, step.level), step.level, step.next_level, eta)
    ratio = torch.exp(_log_probability(step.following, mean, step.spread) - step.log_probability)
    policy = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(1.0 - clip, 1.0 + clip))
    with torch.no_grad():
        base = transition_mean(step.state, base_velocity(step.state, step.level), step.level, step.next_level, eta)
    divergence = ((mean - base) ** 2).mean() / (2.0 * step.spread**2)
    return policy, divergence
