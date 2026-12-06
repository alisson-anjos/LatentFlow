"""Flow-matching Euler sampler for Z-Image (shift=3.0)."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

SHIFT = 3.0


def sigmas(steps: int, shift: float = SHIFT) -> list[float]:
    grid = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    shifted = (shift * grid) / (1.0 + (shift - 1.0) * grid)
    shifted[-1] = 0.0
    return shifted.tolist()


@torch.no_grad()
def sample(
    predict: Callable[[Tensor, Tensor, bool], Tensor],
    noise: Tensor,
    steps: int = 8,
    cfg: float = 1.0,
    shift: float = SHIFT,
) -> Tensor:
    """Integrate ``dx/dt = v`` from ``sigma=1`` to ``0`` (``predict`` returns ``noise - clean``)."""
    x = noise
    levels = sigmas(steps, shift)
    for s_cur, s_nxt in zip(levels[:-1], levels[1:]):
        sigma = torch.tensor([s_cur], device=x.device, dtype=torch.float32)
        v = predict(x, sigma, True)
        if cfg > 1.0 + 1e-4:
            v_uncond = predict(x, sigma, False)
            v = v_uncond + cfg * (v - v_uncond)
        x = x + (s_nxt - s_cur) * v.to(x.dtype)
    return x
