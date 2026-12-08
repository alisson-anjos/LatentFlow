"""FLUX.1 16-channel 8x KL autoencoder used by Z-Image, in pure PyTorch (zero diffusers)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.models.flux2_native.autoencoder import (
    WIDTHS,
    Downsample,
    ResnetBlock,
    Upsample,
    _conv,
    _group_norm,
    _middle,
    _run_middle,
    _saving_memory,
)

Z_CHANNELS = 16
SCALING_FACTOR = 0.3611
SHIFT_FACTOR = 0.1159


class _Encoder16(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = _conv(3, WIDTHS[0])
        self.down = nn.ModuleList()
        prev = WIDTHS[0]
        for level, ch in enumerate(WIDTHS):
            stage = nn.Module()
            stage.block = nn.ModuleList([ResnetBlock(prev, ch), ResnetBlock(ch, ch)])
            if level < len(WIDTHS) - 1:
                stage.downsample = Downsample(ch)
            self.down.append(stage)
            prev = ch
        self.mid = _middle(WIDTHS[-1])
        self.norm_out = _group_norm(WIDTHS[-1])
        self.conv_out = _conv(WIDTHS[-1], 2 * Z_CHANNELS)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv_in(x)
        for stage in self.down:
            for blk in stage.block:
                h = blk(h)
            if hasattr(stage, "downsample"):
                h = stage.downsample(h)
        h = _run_middle(self.mid, h)
        return self.conv_out(F.silu(self.norm_out(h)))


class _Decoder16(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = _conv(Z_CHANNELS, WIDTHS[-1])
        self.mid = _middle(WIDTHS[-1])
        self.up = nn.ModuleList()
        prev = WIDTHS[-1]
        for level, ch in enumerate(reversed(WIDTHS)):
            stage = nn.Module()
            stage.block = nn.ModuleList([ResnetBlock(prev, ch), ResnetBlock(ch, ch), ResnetBlock(ch, ch)])
            if level < len(WIDTHS) - 1:
                stage.upsample = Upsample(ch)
            self.up.insert(0, stage)
            prev = ch
        self.norm_out = _group_norm(WIDTHS[0])
        self.conv_out = _conv(WIDTHS[0], 3)

    def forward(self, z: Tensor) -> Tensor:
        h = self.conv_in(z)
        h = _run_middle(self.mid, h)
        for stage in reversed(self.up):
            for blk in stage.block:
                h = _saving_memory(blk, h)
            if hasattr(stage, "upsample"):
                h = stage.upsample(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class Flux1AutoEncoder(nn.Module):
    """16ch 8x KL VAE matching ``ae.safetensors`` and diffusers ``vae/diffusion_pytorch_model.safetensors``."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _Encoder16()
        self.decoder = _Decoder16()

    def encode(self, pixels: Tensor) -> Tensor:
        mean, _ = self.encoder(pixels).chunk(2, dim=1)
        return (mean - SHIFT_FACTOR) * SCALING_FACTOR

    def decode(self, latents: Tensor) -> Tensor:
        return self.decoder(latents / SCALING_FACTOR + SHIFT_FACTOR)
