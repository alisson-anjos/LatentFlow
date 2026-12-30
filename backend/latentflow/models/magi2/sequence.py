# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the LICENSE file in this folder.
# Modified for LatentFlow: text to video with sound only (no reference slots), one process.

"""Rows, positions and time features of one MAGI-2 forward: [video] [audio] [text], which is also the modality order."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from latentflow.models.magi2.config import Magi2Config


def sound_rows(frames: int, fps: float) -> int:
    """Rows of the sound that belong to a clip of ``frames`` pictures. At 25 fps the last picture is shown twice."""
    return max(1, math.ceil((frames + (1 if fps == 25.0 else 0)) / fps * 44100 / 1024))


def latent_lengths(cfg: Magi2Config, seconds: float, fps: float) -> tuple[int, int]:
    """Latent frames of the video and rows of the sound for a clip of at least ``seconds``. At 25 fps the last frame is
    shown twice."""
    tail, stride = (1 if fps == 25.0 else 0), cfg.video_stride
    count = seconds * fps
    count = round(count) if abs(count - round(count)) < 1e-6 else count
    frames = max(1, math.ceil((count - 1 - tail) / stride) + 1)
    return frames, sound_rows(1 + stride * (frames - 1), fps)


def time_features(channels: int, times: Tensor) -> Tensor:
    half = channels // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=times.device) / half)
    args = (times.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _grid(shape: tuple[int, int, int], reference: tuple[int, int, int], order: Tensor, device, times: Tensor | None = None) -> Tensor:
    """[T * H * W, 10] rows (order, t, h, w, T, H, W, reference T, H, W)."""
    frames, height, width = shape
    t = torch.arange(frames, device=device, dtype=torch.float32) if times is None else times.float()
    axes = torch.meshgrid(t, torch.arange(height, device=device, dtype=torch.float32),
                          torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
    cells = torch.stack(axes, dim=-1).reshape(-1, 3)
    sizes = torch.tensor([*shape, *reference], device=device, dtype=torch.float32).expand(cells.shape[0], -1)
    return torch.cat([order.float().expand(cells.shape[0])[:, None] if order.numel() == 1 else order.float()[:, None], cells, sizes], dim=-1)


def rope_features(coords: Tensor, width: int) -> Tensor:
    """[sin | cos] features of every row, ``width`` in all (less than the size of a head). Height and width count from the middle of the picture."""
    bands = width // 8
    bands = 1.0 / (10000.0 ** (torch.arange(0, bands, dtype=torch.int64, device=coords.device).to(torch.float32) / bands))
    cell, sizes, reference = coords[:, 1:4], coords[:, 4:7], coords[:, 7:10]
    scales = (reference - 1) / (sizes - 1)
    scales[(reference == 1) & (sizes == 1)] = 1
    centers = (sizes - 1) / 2
    centers[:, 0] = 0
    positions = torch.cat([coords[:, :1], (cell - centers) * scales], dim=-1)
    turned = positions.unsqueeze(-1) * bands
    return torch.cat([turned.sin(), turned.cos()], dim=1).flatten(1)


@dataclass
class Layout:
    """What does not change between the steps of one clip."""

    grid: tuple[int, int, int]
    sizes: list[int]  # rows of video, audio, text
    rope: Tensor


def build_layout(cfg: Magi2Config, grid: tuple[int, int, int], audio_rows: int, text_rows: int, fps: float,
                 device: torch.device) -> Layout:
    frames = grid[0]
    seconds = max((1.0 + (frames - 1) * cfg.video_stride) / fps, audio_rows / cfg.audio_latent_fps)
    # the first latent is one frame, at 0; the others sit in the middle of equal shares of the rest
    clock = torch.zeros(1, device=device)
    if frames > 1:
        share = (seconds - 1.0 / fps) / (frames - 1)
        later = 1.0 / fps + share * (torch.arange(frames - 1, device=device, dtype=torch.float32) + 0.5)
        clock = torch.cat([clock, later]) * cfg.time_pos_fps
    parts = [_grid(grid, grid, torch.tensor([0], device=device), device, clock)]
    order = 1
    if audio_rows:
        step = seconds / audio_rows
        heard = (torch.arange(audio_rows, device=device, dtype=torch.float32) + 0.5) * step * cfg.time_pos_fps
        parts.append(_grid((audio_rows, 1, 1), (audio_rows, 1, 1), torch.tensor([order], device=device), device, heard))
        order += 1
    text = _grid((text_rows, 1, 1), (1, 1, 1), torch.arange(order, order + text_rows, device=device), device)
    text[:, 1:4] = 0
    parts.append(text)
    return Layout(grid, [math.prod(grid), audio_rows, text_rows], rope_features(torch.cat(parts), cfg.hidden_size // cfg.num_heads_q))
