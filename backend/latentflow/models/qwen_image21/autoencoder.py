"""Qwen-Image 2.1 RGBA autoencoder (16x spatial, 64 channels), image path.

The released model is a causal video autoencoder; a still picture is one frame, for which its 3D causal
convolutions act as 2D ones and the temporal convolutions are skipped (their weights are kept for loading).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from latentflow.models.qwen_image21.latents import MEAN, STD

BASE, DECODER_BASE, LATENT, PICTURE = 96, 144, 64, 4
MULTIPLIERS = (1, 2, 4, 8, 8)
TEMPORAL = (False, True, True, True)  # which downsampling stages also halve time
RES_BLOCKS = 2


class Norm(nn.Module):
    def __init__(self, dim: int, extra: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones((dim,) + (1,) * extra))
        self.scale = dim**0.5

    def forward(self, x: Tensor) -> Tensor:
        precise = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        return F.normalize(precise, dim=1).to(x.dtype) * self.scale * self.gamma.reshape(1, -1, 1, 1)


class ResidualBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.norm1 = Norm(inputs, 3)
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1)
        self.norm2 = Norm(outputs, 3)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(inputs, outputs, 1) if inputs != outputs else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        skip = self.conv_shortcut(x)
        x = self.conv1(F.silu(self.norm1(x)))
        return self.conv2(F.silu(self.norm2(x))) + skip


class AttentionBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = Norm(dim, 2)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        q, k, v = self.to_qkv(self.norm(x)).flatten(2).transpose(1, 2)[:, None].chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(q, k, v)[:, 0].transpose(1, 2).reshape(batch, channels, height, width)
        return x + self.proj(out)


class MidBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attentions = nn.ModuleList([AttentionBlock(dim)])
        self.resnets = nn.ModuleList([ResidualBlock(dim, dim), ResidualBlock(dim, dim)])

    def forward(self, x: Tensor) -> Tensor:
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Downsample(nn.Module):
    def __init__(self, dim: int, temporal: bool) -> None:
        super().__init__()
        self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=2))
        if temporal:
            self.time_conv = nn.Conv2d(dim, dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.resample(x)


class Upsample(nn.Module):
    def __init__(self, dim: int, temporal: bool) -> None:
        super().__init__()
        self.resample = nn.Sequential(nn.Upsample(scale_factor=2.0, mode="nearest-exact"), nn.Conv2d(dim, dim, 3, padding=1))
        if temporal:
            self.time_conv = nn.Conv2d(dim, dim * 2, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.resample[1](self.resample[0](x.float()).to(x.dtype))


def average_down(x: Tensor, outputs: int, factor_t: int, factor_s: int) -> Tensor:
    """Parameter free shortcut: fold space (and the missing frame, which is zero) into channels and average."""
    if factor_t == 1 and factor_s == 1 and x.shape[1] == outputs:
        return x
    batch, channels, height, width = x.shape
    frames = torch.stack([torch.zeros_like(x)] * (factor_t - 1) + [x], dim=2)
    x = frames.reshape(batch, channels, factor_t, height // factor_s, factor_s, width // factor_s, factor_s)
    x = x.permute(0, 1, 2, 4, 6, 3, 5).reshape(batch, channels * factor_t * factor_s**2, height // factor_s, width // factor_s)
    return x.reshape(batch, outputs, -1, x.shape[2], x.shape[3]).mean(dim=2)


def duplicate_up(x: Tensor, outputs: int, factor_t: int, factor_s: int) -> Tensor:
    """The matching upward shortcut: repeat channels, then unfold space; a still picture keeps the last frame."""
    batch, channels, height, width = x.shape
    x = x.repeat_interleave(outputs * factor_t * factor_s**2 // channels, dim=1)
    x = x.reshape(batch, outputs, factor_t, factor_s, factor_s, height, width)[:, :, factor_t - 1]
    return x.permute(0, 1, 4, 2, 5, 3).reshape(batch, outputs, height * factor_s, width * factor_s)


class DownStage(nn.Module):
    def __init__(self, inputs: int, outputs: int, down: bool, temporal: bool) -> None:
        super().__init__()
        self.factors = (2 if temporal else 1, 2 if down else 1)
        self.outputs = outputs
        self.resnets = nn.ModuleList(ResidualBlock(inputs if i == 0 else outputs, outputs) for i in range(RES_BLOCKS))
        self.downsampler = Downsample(outputs, temporal) if down else None

    def forward(self, x: Tensor) -> Tensor:
        start = x
        for resnet in self.resnets:
            x = resnet(x)
        if self.downsampler is not None:
            x = self.downsampler(x)
        return x + average_down(start, self.outputs, *self.factors)


class UpStage(nn.Module):
    def __init__(self, inputs: int, outputs: int, up: bool, temporal: bool) -> None:
        super().__init__()
        self.factor_t, self.up, self.outputs = (2 if temporal else 1), up, outputs
        self.resnets = nn.ModuleList(ResidualBlock(inputs if i == 0 else outputs, outputs) for i in range(RES_BLOCKS + 1))
        self.upsampler = Upsample(outputs, temporal) if up else None

    def forward(self, x: Tensor) -> Tensor:
        start = x
        for resnet in self.resnets:
            x = resnet(x)
        if not self.up:
            return x
        return self.upsampler(x) + duplicate_up(start, self.outputs, self.factor_t, 2)


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dims = [BASE * m for m in (1, *MULTIPLIERS)]
        last = len(MULTIPLIERS) - 1
        self.conv_in = nn.Conv2d(PICTURE, dims[0], 3, padding=1)
        self.down_blocks = nn.ModuleList(
            DownStage(dims[i], dims[i + 1], i != last, TEMPORAL[i] if i != last else False) for i in range(len(MULTIPLIERS)))
        self.mid_block = MidBlock(dims[-1])
        self.norm_out = Norm(dims[-1], 3)
        self.conv_out = nn.Conv2d(dims[-1], LATENT * 2, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_in(x)
        for stage in self.down_blocks:
            x = stage(x)
        return self.conv_out(F.silu(self.norm_out(self.mid_block(x))))


class Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dims = [DECODER_BASE * m for m in (MULTIPLIERS[-1], *MULTIPLIERS[::-1])]
        temporal = TEMPORAL[::-1]
        last = len(MULTIPLIERS) - 1
        self.conv_in = nn.Conv2d(LATENT, dims[0], 3, padding=1)
        self.mid_block = MidBlock(dims[0])
        self.up_blocks = nn.ModuleList(
            UpStage(dims[i], dims[i + 1], i != last, temporal[i] if i != last else False) for i in range(len(MULTIPLIERS)))
        self.norm_out = Norm(dims[-1], 3)
        self.conv_out = nn.Conv2d(dims[-1], PICTURE, 3, padding=1)
        self.gradient_checkpointing = False

    def forward(self, x: Tensor) -> Tensor:
        x = self.mid_block(self.conv_in(x))
        for stage in self.up_blocks:
            x = checkpoint(stage, x, use_reentrant=False) if self.gradient_checkpointing and torch.is_grad_enabled() else stage(x)
        return self.conv_out(F.silu(self.norm_out(x)))


class QwenImage21AutoEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = Encoder()
        self.quant_conv = nn.Conv2d(LATENT * 2, LATENT * 2, 1)
        self.post_quant_conv = nn.Conv2d(LATENT, LATENT, 1)
        self.decoder = Decoder()

    @staticmethod
    def _statistics(like: Tensor) -> tuple[Tensor, Tensor]:
        return tuple(like.new_tensor(v).view(1, -1, 1, 1) for v in (MEAN, STD))

    def encode(self, pixels: Tensor) -> Tensor:
        """RGBA in [-1, 1] to the normalised latent (distribution mean)."""
        moments = self.quant_conv(self.encoder(pixels))
        mean, std = self._statistics(moments)
        return (moments[:, :LATENT] - mean) / std

    def decode(self, latent: Tensor) -> Tensor:
        mean, std = self._statistics(latent)
        return self.decoder(self.post_quant_conv(latent * std + mean)).clamp(-1.0, 1.0)
