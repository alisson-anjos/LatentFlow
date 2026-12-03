"""Where LTX-2 tokens sit: pixel and second bounds for video, second bounds for sound."""

from __future__ import annotations

import torch
from torch import Tensor

TIME_STRIDE, SPACE_STRIDE = 8, 32
AUDIO_RATE, AUDIO_HOP, AUDIO_STRIDE = 16000, 160, 4
AUDIO_STEPS_PER_SECOND = AUDIO_RATE / AUDIO_HOP / AUDIO_STRIDE  # 25


def video_positions(frames: int, height: int, width: int, fps: float, device: torch.device) -> Tensor:
    """Latent sizes -> (1, 3, tokens, 2): start and end of every token (seconds, pixels, pixels). The first latent
    frame covers one picture (the autoencoder is causal)."""
    axes = [torch.arange(n, dtype=torch.float32, device=device) for n in (frames, height, width)]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij")).reshape(3, -1)
    bounds = torch.stack((grid, grid + 1), dim=-1)
    scale = torch.tensor((TIME_STRIDE, SPACE_STRIDE, SPACE_STRIDE), dtype=torch.float32, device=device).view(3, 1, 1)
    bounds = bounds * scale
    bounds[0] = (bounds[0] + 1 - TIME_STRIDE).clamp(min=0) / fps
    return bounds[None]


def audio_positions(steps: int, device: torch.device) -> Tensor:
    """(1, 1, steps, 2) start and end seconds of every audio latent."""
    index = torch.arange(steps + 1, dtype=torch.float32, device=device)
    seconds = (index * AUDIO_STRIDE + 1 - AUDIO_STRIDE).clamp(min=0) * AUDIO_HOP / AUDIO_RATE
    return torch.stack((seconds[:-1], seconds[1:]), dim=-1)[None, None]
