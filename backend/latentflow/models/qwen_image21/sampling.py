"""The flow matching schedule of Qwen-Image 2.1 and an Euler sampler with classifier free guidance."""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor

_BASE_TOKENS, _MAX_TOKENS, _BASE_SHIFT, _MAX_SHIFT, _TERMINAL = 256, 8192, 0.5, 0.9, 0.02


def schedule(steps: int, latent_tokens: int) -> Tensor:
    """``steps + 1`` noise levels from 1 to 0, shifted by the picture size and stretched to end at 0.02."""
    slope = (_MAX_SHIFT - _BASE_SHIFT) / (_MAX_TOKENS - _BASE_TOKENS)
    mu = latent_tokens * slope + _BASE_SHIFT - slope * _BASE_TOKENS
    plain = torch.linspace(1.0, 0.0, steps + 1)[:-1]
    shifted = math.exp(mu) / (math.exp(mu) + (1.0 / plain - 1.0))
    one_minus = 1.0 - shifted
    stretched = 1.0 - one_minus / (one_minus[-1] / (1.0 - _TERMINAL))
    return torch.cat((stretched, torch.zeros(1)))


def sample(predict: Callable[[Tensor, Tensor, bool], Tensor], noise: Tensor, steps: int, cfg: float) -> Tensor:
    latent = noise
    sigmas = schedule(steps, noise.shape[2] * noise.shape[3])
    for current, following in zip(sigmas[:-1], sigmas[1:]):
        sigma = current.reshape(1).to(latent.device)
        velocity = predict(latent, sigma, True)
        if cfg != 1.0:
            other = predict(latent, sigma, False)
            velocity = other + cfg * (velocity - other)
        latent = latent + (following - current).to(latent.device) * velocity
    return latent
