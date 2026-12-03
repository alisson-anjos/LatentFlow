"""The packed sequence of MiniMax-H3-Image and its six distilled sampling steps."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import Tensor

#: noise levels the checkpoint was distilled on, one output head each
SIGMAS = (1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132)
#: time value (1 = clean) at which reference pictures are held
REFERENCE_TIME = 0.999
TEXT_TAG, PICTURE_TAG = 1, 0
MIN_CANVAS_AREA = 2048 * 2048
MULTIPLE = 32


def patchify(latent: Tensor) -> Tensor:
    """(1, C, H, W) -> (H/2 * W/2, 4 C)."""
    _, channels, height, width = latent.shape
    parts = latent.reshape(channels, height // 2, 2, width // 2, 2).permute(1, 3, 0, 2, 4)
    return parts.reshape(height // 2 * (width // 2), channels * 4)


def unpatchify(rows: Tensor, height: int, width: int) -> Tensor:
    channels = rows.shape[-1] // 4
    parts = rows.reshape(height // 2, width // 2, channels, 2, 2).permute(2, 0, 3, 1, 4)
    return parts.reshape(1, channels, height, width)


def _axis(size: int, area_side: float) -> Tensor:
    ratio = size / area_side
    return torch.from_numpy(np.linspace((1.0 - ratio) / 2.0, (1.0 + ratio) / 2.0, size // 2, endpoint=False) * 32)


def _frame(height: int, width: int) -> Tensor:
    side = math.sqrt(height * width)
    rows, cols = torch.meshgrid(_axis(height, side), _axis(width, side), indexing="ij")
    return torch.stack((rows.reshape(-1), cols.reshape(-1)), dim=-1)


@dataclass
class Layout:
    positions: Tensor  # (rows, 3)
    tags: Tensor  # (rows,)
    time_index: Tensor  # (rows,)
    reference_rows: int


def layout(text_tags: Tensor, references: list[tuple[int, int]], target: tuple[int, int], device: torch.device) -> Layout:
    """``[text | references | picture]``; every picture is one step on the first rotary axis after the text.
    Sizes are latent heights and widths."""
    words = text_tags.shape[0]
    grids = [_frame(*size) for size in (*references, target)]
    rows = words + sum(g.shape[0] for g in grids)
    positions = torch.zeros(rows, 3, dtype=torch.float64)
    positions[:words, 0] = torch.arange(words, dtype=torch.float64)
    cursor = words
    for step, grid in enumerate(grids):
        positions[cursor : cursor + grid.shape[0], 0] = float(words + step)
        positions[cursor : cursor + grid.shape[0], 1:] = grid
        cursor += grid.shape[0]
    reference_rows = sum(g.shape[0] for g in grids[:-1])
    tags = torch.full((rows,), PICTURE_TAG, dtype=torch.long)
    tags[:words] = text_tags.long().cpu()
    time_index = torch.zeros(rows, dtype=torch.long)
    time_index[words : words + reference_rows] = 1
    return Layout(positions.float().to(device), tags.to(device), time_index.to(device), reference_rows)


def head_for(sigma: float) -> int:
    return min(range(len(SIGMAS)), key=lambda i: abs(SIGMAS[i] - sigma))


def canvas(width: int, height: int, minimum: int = MIN_CANVAS_AREA) -> tuple[int, int]:
    """Small requests are generated at the model's native area and scaled down afterwards."""
    scale = max(1.0, math.sqrt(minimum / (width * height)))
    return tuple(max(MULTIPLE, round(side * scale / MULTIPLE) * MULTIPLE) for side in (width, height))


def sample(predict: Callable[[Tensor, float, bool], Tensor], noise: Tensor, cfg: float) -> Tensor:
    """Euler over the distilled levels; ``predict`` returns the velocity from data to noise."""
    levels = (*SIGMAS, 0.0)
    latent = noise
    for current, following in zip(levels[:-1], levels[1:]):
        velocity = predict(latent, current, True)
        if cfg != 1.0:
            other = predict(latent, current, False)
            velocity = other + cfg * (velocity - other)
        latent = latent + (following - current) * velocity
    return latent
