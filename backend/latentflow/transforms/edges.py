"""Sobel gradients and the Canny detector in plain PyTorch. Inputs are (1, 1, H, W) in [0, 1]."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def smooth(plane: Tensor, sigma: float) -> Tensor:
    if sigma <= 0:
        return plane
    reach = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-reach, reach + 1, dtype=plane.dtype)
    kernel = torch.exp(-(x**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    plane = F.conv2d(F.pad(plane, (reach, reach, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
    return F.conv2d(F.pad(plane, (0, 0, reach, reach), mode="replicate"), kernel.view(1, 1, -1, 1))


def sobel(plane: Tensor, sigma: float) -> tuple[Tensor, Tensor, Tensor]:
    """Gradient magnitude (a unit step gives 1) and its x and y parts."""
    plane = F.pad(smooth(plane, sigma), (1, 1, 1, 1), mode="replicate")
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=plane.dtype) / 4.0
    gx, gy = F.conv2d(plane, kx.view(1, 1, 3, 3)), F.conv2d(plane, kx.t().reshape(1, 1, 3, 3))
    return torch.sqrt(gx**2 + gy**2), gx, gy


def canny(plane: Tensor, sigma: float, low: float, high: float) -> Tensor:
    magnitude, gx, gy = sobel(plane, sigma)
    # non maximum suppression along the gradient, in four directions
    angle = torch.rad2deg(torch.atan2(gy, gx)) % 180
    direction = ((angle + 22.5) // 45).long() % 4
    padded = F.pad(magnitude, (1, 1, 1, 1))
    height, width = magnitude.shape[-2:]
    keep = torch.zeros_like(magnitude, dtype=torch.bool)
    for index, (dy, dx) in enumerate(((0, 1), (1, 1), (1, 0), (1, -1))):
        ahead = padded[..., 1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
        behind = padded[..., 1 - dy : 1 - dy + height, 1 - dx : 1 - dx + width]
        keep |= (direction == index) & (magnitude >= ahead) & (magnitude > behind)
    strong = keep & (magnitude >= high)
    weak = keep & (magnitude >= low)
    # hysteresis: weak pixels survive when connected to strong ones
    edges = strong
    while True:
        grown = (F.max_pool2d(edges.float(), 3, 1, 1) > 0) & weak
        grown |= edges
        if torch.equal(grown, edges):
            return edges.float()
        edges = grown
