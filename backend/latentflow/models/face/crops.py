"""Cutting a face out of a picture so that gradients still reach the picture."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

#: context around the detected box that the landmark model expects
MARGIN = 1.25


def crop_box(image: Tensor, box: Tensor, size: int, margin: float = MARGIN) -> Tensor:
    """The enlarged ``box`` of ``image`` (1, C, H, W) resampled to ``size``; parts outside the picture are black."""
    height, width = image.shape[-2:]
    x1, y1, x2, y2 = box.unbind()
    centre_x, centre_y = (x1 + x2) / 2, (y1 + y2) / 2
    half_x, half_y = (x2 - x1) * margin / 2, (y2 - y1) * margin / 2
    steps = (torch.arange(size, device=image.device, dtype=torch.float32) + 0.5) / size
    xs = centre_x - half_x + steps * 2 * half_x
    ys = centre_y - half_y + steps * 2 * half_y
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack((2 * grid_x / width - 1, 2 * grid_y / height - 1), dim=-1)[None]
    return F.grid_sample(image.float(), grid.float(), align_corners=False, padding_mode="zeros")
