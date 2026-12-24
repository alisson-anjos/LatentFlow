"""Turns a real clip into a flat drawing without a model: texture gone, soft colour bands, optional ink lines.

The result stays pixel aligned with the clip, so it can be the guide of a LoRA that has to invent real texture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from latentflow.engine.detail_melt import _grid, blur, motion_back, sample

GRAY = (0.299, 0.587, 0.114)


@dataclass(frozen=True)
class Style:
    work: int = 540  # px of the short side the drawing is made at: lower is simpler
    smooth: int = 6  # rounds of edge preserving smoothing
    bands: int = 9  # steps of brightness
    ink: float = 0.75  # darkness of the lines, 0 leaves them out
    color: float = 1.2  # saturation


def smooth_flat(x: Tensor, rounds: int, reach: int = 4, color: float = 22 / 255, space: float = 7.0) -> Tensor:
    """Bilateral filter: flattens texture and keeps edges. ``x`` is (1, 3, h, w), 0..1."""
    h, w = x.shape[-2:]
    offsets = [(dy, dx) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1) if dy * dy + dx * dx <= reach * reach]
    for _ in range(rounds):
        padded = F.pad(x, (reach,) * 4, mode="reflect")
        total, weight = torch.zeros_like(x), torch.zeros_like(x[:, :1])
        for dy, dx in offsets:
            near = padded[..., reach + dy : reach + dy + h, reach + dx : reach + dx + w]
            k = torch.exp(-0.5 * ((near - x).abs().sum(1, keepdim=True) / color) ** 2 - 0.5 * (dy * dy + dx * dx) / space**2)
            total, weight = total + near * k, weight + k
        x = total / weight
    return x


def draw(x: Tensor, style: Style) -> tuple[Tensor, Tensor]:
    """A small picture (1, 3, h, w) -> its flat colours and its ink (1 = paper, 0 = black)."""
    gray = torch.tensor(GRAY, device=x.device).view(1, 3, 1, 1)
    x = smooth_flat(x, style.smooth)
    y = (x * gray).sum(1, keepdim=True)
    light = y.clamp(min=0) ** (1 / 2.2) * style.bands  # even steps for the eye
    step = light.floor()
    banded = (step + 0.5 + 0.5 * torch.tanh((light - step - 0.5) * 6)) / style.bands
    level = (0.75 * banded + 0.25 * light / style.bands) ** 2.2
    flat = ((x - y) * style.color + y) * (level + 0.01) / (y + 0.01)
    edge = blur(y, 1.0) - 0.98 * blur(y, 1.7)
    ink = 1 + style.ink * torch.tanh(45 * edge.clamp(max=0))
    return flat.clamp(0, 1), ink


@torch.no_grad()
def drawing(frames: Tensor, style: Style = Style(), device: torch.device | str = "cpu") -> Tensor:
    """``frames`` (n, h, w, 3), uint8, on the CPU -> the same clip as a drawing. Lines and bands follow the motion, so they do not flicker."""
    device = torch.device(device)
    n, h, w, _ = frames.shape
    scale = min(1.0, style.work / min(h, w))
    size = (max(16, round(h * scale)), max(16, round(w * scale)))
    small = torch.cat([F.interpolate(frames[i : i + 1].to(device).permute(0, 3, 1, 2).float() / 255, size, mode="area") for i in range(n)])
    half = F.interpolate((small * torch.tensor(GRAY, device=device).view(1, 3, 1, 1)).sum(1, keepdim=True), (size[0] // 2, size[1] // 2), mode="area")
    back = F.interpolate(motion_back(half), size, mode="bilinear", align_corners=False) * 2
    grid, out, last = _grid(*size, device), torch.empty_like(frames), None
    for t in range(n):
        now = torch.cat(draw(small[t : t + 1], style), 1)
        if last is not None:
            at = grid + back[t : t + 1]
            before = sample(torch.cat((last, small[t - 1 : t]), 1), at, "bilinear")
            same = torch.exp(-((blur((before[:, 4:] - small[t : t + 1]).abs().sum(1, keepdim=True), 1.0) / 0.08) ** 2))  # not where the match fails
            now = now + 0.6 * same * (before[:, :4] - now)
        last = now
        big = F.interpolate(now, (h, w), mode="bicubic", align_corners=False)
        out[t] = ((big[0, :3] * big[0, 3:]).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu()
    return out


def random_style(rng, simplify: float, ink: float) -> Style:
    """A different hand for every clip, so a LoRA learns to add texture and not to undo one filter. A third has no lines."""
    return Style(
        work=round(rng.uniform(420, 660) / math.sqrt(max(simplify, 0.1))),
        smooth=max(1, round(rng.uniform(4, 8) * simplify)),
        bands=rng.randint(7, 16),
        ink=0.0 if rng.random() < 1 / 3 else ink * rng.uniform(0.4, 1.0),
        color=rng.uniform(1.0, 1.25),
    )
