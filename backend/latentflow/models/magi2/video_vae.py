# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
# the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# The encoder of the Wan2.2 VAE (https://github.com/Wan-Video/Wan2.2, wan/modules/vae2_2.py).
# Modified for LatentFlow: encoder only, rewritten with the state of the causal layers kept inside them.

"""RGB video to the 48 channel latents of MAGI-2: 16x smaller in both directions, 4 frames per latent after the first."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

MEAN = (-0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375,
        -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729,
        0.0899, -0.2799, -0.1230, -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433,
        -0.2944, 0.3573, -0.0548, -0.1681, -0.0667)
STD = (0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
       0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659, 0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
       0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744)


class CausalConv3d(nn.Conv3d):
    """Sees only earlier frames; it remembers the last ones, so a clip can be given in pieces."""

    def __init__(self, channels: int, out: int, size: int) -> None:
        super().__init__(channels, out, size, padding=(0, size // 2, size // 2))
        self.back, self.past = size - 1, None

    def forward(self, x: Tensor) -> Tensor:
        if self.back:
            past = x.new_zeros(*x.shape[:2], self.back, *x.shape[3:]) if self.past is None else self.past
            x = torch.cat([past, x], dim=2)
            self.past = x[:, :, -self.back:].clone()
        return super().forward(x)


class ChannelNorm(nn.Module):
    def __init__(self, dim: int, axes: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim, *[1] * axes))

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(x, dim=1) * x.shape[1] ** 0.5 * self.gamma


class Residual(nn.Module):
    def __init__(self, dim: int, out: int) -> None:
        super().__init__()
        self.residual = nn.Sequential(ChannelNorm(dim, 3), nn.SiLU(), CausalConv3d(dim, out, 3),
                                      ChannelNorm(out, 3), nn.SiLU(), nn.Identity(), CausalConv3d(out, out, 3))
        self.shortcut = CausalConv3d(dim, out, 1) if dim != out else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.residual(x) + self.shortcut(x)


class FrameAttention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm, self.to_qkv, self.proj = ChannelNorm(dim, 2), nn.Conv2d(dim, dim * 3, 1), nn.Conv2d(dim, dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        frames = x.transpose(1, 2).flatten(0, 1)
        q, k, v = self.to_qkv(self.norm(frames)).flatten(2).transpose(1, 2).chunk(3, dim=-1)
        seen = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        out = self.proj(seen.transpose(1, 2).reshape(frames.shape))
        return x + out.unflatten(0, (x.shape[0], x.shape[2])).transpose(1, 2)


class Halve(nn.Module):
    """Half the width and height, and with ``time`` also half the frames after the first."""

    def __init__(self, dim: int, time: bool) -> None:
        super().__init__()
        self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=2))
        self.time_conv = nn.Conv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1)) if time else None
        self.past: Tensor | None = None

    def forward(self, x: Tensor) -> Tensor:
        batch, frames = x.shape[0], x.shape[2]
        x = self.resample(x.transpose(1, 2).flatten(0, 1)).unflatten(0, (batch, frames)).transpose(1, 2)
        if self.time_conv is None:
            return x
        past, self.past = self.past, x[:, :, -1:].clone()
        return x if past is None else self.time_conv(torch.cat([past, x], dim=2))


class Stage(nn.Module):
    def __init__(self, dim: int, out: int, halve: bool, time: bool) -> None:
        super().__init__()
        self.out, self.space, self.time = out, 2 if halve else 1, 2 if time else 1
        layers = [Residual(dim, out), Residual(out, out)]
        self.downsamples = nn.Sequential(*layers, *([Halve(out, time)] if halve else []))

    def average(self, x: Tensor) -> Tensor:
        """The skip path: neighbours become channels, and groups of channels are averaged."""
        x = F.pad(x, (0, 0, 0, 0, -x.shape[2] % self.time, 0))
        batch, channels, frames, height, width = x.shape
        x = x.view(batch, channels, frames // self.time, self.time, height // self.space, self.space, width // self.space, self.space)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6)
        return x.reshape(batch, self.out, -1, *x.shape[5:]).mean(dim=2)

    def forward(self, x: Tensor) -> Tensor:
        return self.downsamples(x) + self.average(x)


class Encoder(nn.Module):
    def __init__(self, dim: int, z: int) -> None:
        super().__init__()
        widths = [dim, dim, dim * 2, dim * 4, dim * 4]
        self.conv1 = CausalConv3d(12, dim, 3)
        self.downsamples = nn.Sequential(*(Stage(widths[i], widths[i + 1], halve=i < 3, time=i in (1, 2)) for i in range(4)))
        top = widths[-1]
        self.middle = nn.Sequential(Residual(top, top), FrameAttention(top), Residual(top, top))
        self.head = nn.Sequential(ChannelNorm(top, 3), nn.SiLU(), CausalConv3d(top, z, 3))

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.middle(self.downsamples(self.conv1(x))))


class VideoEncoder(nn.Module):
    def __init__(self, dim: int = 160, channels: int = 48) -> None:
        super().__init__()
        self.encoder, self.conv1 = Encoder(dim, channels * 2), CausalConv3d(channels * 2, channels * 2, 1)
        self.mean, self.std = (torch.tensor(v[:channels]).view(1, -1, 1, 1, 1) for v in (MEAN, STD))

    def _forget(self) -> None:
        for module in self.modules():
            if hasattr(module, "past"):
                module.past = None

    @torch.no_grad()
    def forward(self, video: Tensor) -> Tensor:
        """[B, 3, 1 + 4 n, H, W] in -1 to 1 -> [B, 48, 1 + n, H / 16, W / 16]. Width and height are multiples of 16."""
        self._forget()
        x = F.pixel_unshuffle(video.transpose(1, 2).transpose(3, 4), 2).transpose(3, 4).transpose(1, 2)
        try:
            pieces = [x[:, :, :1], *x[:, :, 1:].split(4, dim=2)] if x.shape[2] > 1 else [x]
            latent = self.conv1(torch.cat([self.encoder(piece) for piece in pieces], dim=2)).chunk(2, dim=1)[0].float()
        finally:
            self._forget()
        return (latent - self.mean.to(latent)) / self.std.to(latent)


def load_video_encoder(path: Path, device: torch.device, dtype: torch.dtype) -> VideoEncoder:
    """From ``Wan2.2_VAE.pth`` or the same weights as .safetensors."""
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        weights = load_file(str(path))
    else:
        weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model = VideoEncoder()
    wanted = model.state_dict()
    missing = [name for name in wanted if name not in weights or weights[name].shape != wanted[name].shape]
    if missing:
        raise RuntimeError(f"{path.name} is not the Wan2.2 VAE that MAGI-2 uses (48 channels): '{missing[0]}' does not fit.")
    model.load_state_dict({name: weights[name] for name in wanted}, assign=True)
    return model.to(device, dtype).eval().requires_grad_(False)
