"""Latent tokens, position ids, the resolution dependent schedule and Euler sampling with CFG."""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor


def image_tokens(latent: Tensor) -> tuple[Tensor, Tensor]:
    """(B, C, H, W) -> tokens (B, H * W, C) and their (t, h, w, l) positions."""
    batch, _, height, width = latent.shape
    ids = torch.cartesian_prod(torch.arange(1), torch.arange(height), torch.arange(width), torch.arange(1))
    return latent.flatten(2).transpose(1, 2), ids.float().to(latent.device).expand(batch, -1, -1)


def tokens_to_latent(tokens: Tensor, height: int, width: int) -> Tensor:
    return tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], height, width)


REFERENCE_TIME_STEP = 10


def reference_tokens(latents: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Tokens of the reference images; image ``i`` sits at time coordinate ``10 * (i + 1)``."""
    parts = [image_tokens(latent) for latent in latents]
    for index, (_, ids) in enumerate(parts):
        ids = ids.clone()
        ids[..., 0] = REFERENCE_TIME_STEP * (index + 1)
        parts[index] = (parts[index][0], ids)
    return torch.cat([t for t, _ in parts], dim=1), torch.cat([i for _, i in parts], dim=1)


def text_ids(batch: int, length: int, device: torch.device) -> Tensor:
    ids = torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(length))
    return ids.float().to(device).expand(batch, -1, -1)


def _mu(sequence_length: int, steps: int) -> float:
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if sequence_length > 4300:
        return a2 * sequence_length + b2
    at_200, at_10 = a2 * sequence_length + b2, a1 * sequence_length + b1
    slope = (at_200 - at_10) / 190.0
    return slope * steps + at_200 - 200.0 * slope


def schedule(steps: int, sequence_length: int) -> list[float]:
    """Noise levels from 1 to 0, shifted according to the image size."""
    shift = math.exp(_mu(sequence_length, steps))
    out = []
    for t in torch.linspace(1, 0, steps + 1).tolist():
        out.append(0.0 if t <= 0 else shift / (shift + (1 / t - 1)))
    return out


@torch.no_grad()
def sample(
    predict: Callable[[Tensor, Tensor, bool], Tensor],
    noise: Tensor,
    steps: int,
    guidance: float,
) -> Tensor:
    """``predict(latent, sigma, conditional)`` returns the velocity; classifier free guidance when guidance > 1."""
    latent = noise
    levels = schedule(steps, noise.shape[2] * noise.shape[3])
    for current, following in zip(levels[:-1], levels[1:]):
        sigma = torch.full((latent.shape[0],), current, device=latent.device)
        velocity = predict(latent, sigma, True)
        if guidance > 1.0:
            unconditional = predict(latent, sigma, False)
            velocity = unconditional + guidance * (velocity - unconditional)
        latent = latent + (following - current) * velocity
    return latent
