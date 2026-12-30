# Copyright (c) 2023 Stability AI
# Copyright (c) 2023-present, Descript
# Copyright (c) 2024 NVIDIA CORPORATION.
# Copyright (c) The εar-VAE Authors (Eps-Acoustic-Revolution-Lab).
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
# the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# The encoder of εar-VAE (https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE), which builds on stable-audio-tools,
# BigVGAN (SnakeBeta) and descript-audio-codec, all three under the MIT License (texts in SOUND_LICENSES.md).
# Modified for LatentFlow: encoder only, with the weight normalization folded into plain convolutions.

"""Stereo sound at 44.1 kHz to the 64 channel latents of MAGI-2, one for every 1024 samples."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor, nn

RATE, HOP = 44100, 1024


class Snake(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha, self.beta = nn.Parameter(torch.zeros(channels)), nn.Parameter(torch.zeros(channels))

    def forward(self, x: Tensor) -> Tensor:
        return x + torch.sin(x * self.alpha.exp()[:, None]) ** 2 / (self.beta.exp()[:, None] + 1e-9)


class Unit(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(Snake(channels), nn.Conv1d(channels, channels, 7, dilation=dilation, padding=dilation * 3),
                                    Snake(channels), nn.Conv1d(channels, channels, 1))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.layers(x)


class Shrink(nn.Module):
    def __init__(self, channels: int, out: int, stride: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(*(Unit(channels, d) for d in (1, 3, 9)), Snake(channels),
                                    nn.Conv1d(channels, out, 2 * stride, stride=stride, padding=math.ceil(stride / 2)))

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class SoundEncoder(nn.Module):
    def __init__(self, channels: int = 128, latent: int = 64, widths: tuple[int, ...] = (1, 1, 2, 4, 8, 16),
                 strides: tuple[int, ...] = (2, 4, 4, 4, 8)) -> None:
        super().__init__()
        sizes = [channels * w for w in widths]
        self.layers = nn.Sequential(nn.Conv1d(2, sizes[0], 7, padding=3),
                                    *(Shrink(sizes[i], sizes[i + 1], s) for i, s in enumerate(strides)),
                                    Snake(sizes[-1]), nn.Conv1d(sizes[-1], latent * 2, 3, padding=1))
        self.register_buffer("mean", torch.zeros(latent), persistent=False)
        self.register_buffer("std", torch.ones(latent), persistent=False)

    @torch.no_grad()
    def forward(self, wave: Tensor) -> Tensor:
        """[2, S] -> [S / 1024, 64], the normalized mean of the posterior."""
        mean = self.layers(wave[None].to(self.mean)).chunk(2, dim=1)[0][0].t()
        return (mean - self.mean) / self.std


def _plain(weights: dict[str, Tensor]) -> dict[str, Tensor]:
    """The encoder part, with ``weight = g * v / |v|``."""
    out = {}
    for name, tensor in weights.items():
        if not name.startswith("encoder."):
            continue
        name = name.removeprefix("encoder.")
        if name.endswith("weight_g"):
            other = weights[f"encoder.{name[:-1]}v"].float()
            out[name[:-2]] = tensor.float() * other / other.flatten(1).norm(dim=1)[:, None, None]
        elif not name.endswith("weight_v"):
            out[name] = tensor.float()
    return out


def load_sound_encoder(path: Path, stats: Path, device: torch.device) -> SoundEncoder:
    from safetensors.torch import load_file

    model = SoundEncoder()
    model.load_state_dict(_plain(torch.load(path, map_location="cpu", weights_only=True)))
    numbers = load_file(str(stats))
    model.mean, model.std = numbers["mean"].float().flatten(), numbers["std"].float().flatten()
    return model.to(device).eval().requires_grad_(False)
