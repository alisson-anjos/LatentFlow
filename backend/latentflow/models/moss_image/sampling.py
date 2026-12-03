"""MOSS-Image's noise levels (a shifted grid snapped to the 1000 training levels) and an Euler sampler."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

_LEVELS = 1000


def _grid(count: int, shift: float, start: float = 1.0) -> Tensor:
    values = torch.linspace(start, shift / (_LEVELS + shift - 1), count)
    return shift * values / (1 + (shift - 1) * values)


def schedule(steps: int, shift: float = 5.0) -> Tensor:
    """Noise levels from 1 down, followed by 0."""
    wanted = _grid(steps, shift)
    training = _grid(_LEVELS, 1.0).flip(0)
    upper = torch.searchsorted(training, wanted).clamp(max=_LEVELS - 1)
    lower = (upper - 1).clamp(min=0)
    nearest = torch.where((wanted - training[lower]).abs() <= (training[upper] - wanted).abs(), lower, upper)
    return torch.cat((torch.unique_consecutive(training[nearest]), torch.zeros(1)))


def sample(predict: Callable[[Tensor, Tensor, bool], Tensor], noise: Tensor, steps: int, cfg: float) -> Tensor:
    latent = noise
    levels = schedule(steps)
    for current, following in zip(levels[:-1], levels[1:]):
        sigma = current.reshape(1).to(latent.device)
        velocity = predict(latent, sigma, True)
        if cfg != 1.0:
            other = predict(latent, sigma, False)
            velocity = other + cfg * (velocity - other)
        latent = latent + (following - current).to(latent.device) * velocity
    return latent
