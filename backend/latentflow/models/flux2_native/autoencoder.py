"""FLUX.2 autoencoder: 8x convolutional VAE, 2x2 patching and a fixed batch-norm of the latents."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

WIDTHS = (128, 256, 512, 512)
Z_CHANNELS = 32
BN_EPS = 1e-4


def _group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(32, channels, eps=1e-6, affine=True)


def _conv(inputs: int, outputs: int, kernel: int = 3, stride: int = 1, padding: int = 1) -> nn.Conv2d:
    return nn.Conv2d(inputs, outputs, kernel, stride, padding)


class AttnBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = _group_norm(channels)
        self.q, self.k, self.v, self.proj_out = (_conv(channels, channels, 1, 1, 0) for _ in range(4))

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        batch, channels, height, width = h.shape
        q, k, v = (layer(h).reshape(batch, 1, channels, -1).transpose(2, 3) for layer in (self.q, self.k, self.v))
        out = F.scaled_dot_product_attention(q, k, v).transpose(2, 3).reshape(batch, channels, height, width)
        return x + self.proj_out(out)


class ResnetBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.norm1, self.conv1 = _group_norm(inputs), _conv(inputs, outputs)
        self.norm2, self.conv2 = _group_norm(outputs), _conv(outputs, outputs)
        self.nin_shortcut = _conv(inputs, outputs, 1, 1, 0) if inputs != outputs else None

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return (x if self.nin_shortcut is None else self.nin_shortcut(x)) + h


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = _conv(channels, channels, 3, 2, 0)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = _conv(channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


def _middle(channels: int) -> nn.Module:
    middle = nn.Module()
    middle.block_1, middle.attn_1, middle.block_2 = ResnetBlock(channels, channels), AttnBlock(channels), ResnetBlock(channels, channels)
    return middle


def _saving_memory(module: nn.Module, h: Tensor) -> Tensor:
    """Image space losses differentiate through the decoder; keeping every block's activations would double the
    memory of a 1024px step, so only each block's input is kept and the block is computed again."""
    if torch.is_grad_enabled() and h.requires_grad:
        return checkpoint(module, h, use_reentrant=False)
    return module(h)


def _run_middle(middle: nn.Module, x: Tensor) -> Tensor:
    return middle.block_2(middle.attn_1(middle.block_1(x)))


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.quant_conv = _conv(2 * Z_CHANNELS, 2 * Z_CHANNELS, 1, 1, 0)
        self.conv_in = _conv(3, WIDTHS[0])
        self.down = nn.ModuleList()
        channels = WIDTHS[0]
        for level, width in enumerate(WIDTHS):
            stage = nn.Module()
            stage.block = nn.ModuleList()
            for _ in range(2):
                stage.block.append(ResnetBlock(channels, width))
                channels = width
            if level != len(WIDTHS) - 1:
                stage.downsample = Downsample(channels)
            self.down.append(stage)
        self.mid = _middle(channels)
        self.norm_out, self.conv_out = _group_norm(channels), _conv(channels, 2 * Z_CHANNELS)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv_in(x)
        for stage in self.down:
            for block in stage.block:
                h = block(h)
            if hasattr(stage, "downsample"):
                h = stage.downsample(h)
        h = _run_middle(self.mid, h)
        return self.quant_conv(self.conv_out(F.silu(self.norm_out(h))))


class Decoder(nn.Module):
    def __init__(self, widths: tuple[int, ...] = WIDTHS) -> None:
        super().__init__()
        self.post_quant_conv = _conv(Z_CHANNELS, Z_CHANNELS, 1, 1, 0)
        channels = widths[-1]
        self.conv_in = _conv(Z_CHANNELS, channels)
        self.mid = _middle(channels)
        stages = []
        for level in reversed(range(len(widths))):
            stage = nn.Module()
            stage.block = nn.ModuleList()
            for _ in range(3):
                stage.block.append(ResnetBlock(channels, widths[level]))
                channels = widths[level]
            if level != 0:
                stage.upsample = Upsample(channels)
            stages.insert(0, stage)
        self.up = nn.ModuleList(stages)
        self.norm_out, self.conv_out = _group_norm(channels), _conv(channels, 3)

    def forward(self, z: Tensor) -> Tensor:
        h = _run_middle(self.mid, self.conv_in(self.post_quant_conv(z)))
        for stage in reversed(self.up):
            for block in stage.block:
                h = _saving_memory(block, h)
            if hasattr(stage, "upsample"):
                h = _saving_memory(stage.upsample, h)
        return self.conv_out(F.silu(self.norm_out(h)))


class LatentStats(nn.Module):
    """Fixed per channel statistics of the patched latents (stored as batch-norm buffers in the checkpoint)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_var", torch.ones(channels))

    def stats(self, like: Tensor) -> tuple[Tensor, Tensor]:
        mean = self.running_mean.view(1, -1, 1, 1)
        std = torch.sqrt(self.running_var.view(1, -1, 1, 1) + BN_EPS)
        return mean.to(like.dtype), std.to(like.dtype)


class Flux2AutoEncoder(nn.Module):
    """Images in [-1, 1] <-> normalised latents of shape (B, 128, H / 16, W / 16)."""

    def __init__(self, decoder_widths: tuple[int, ...] = WIDTHS) -> None:
        super().__init__()
        self.encoder, self.decoder = Encoder(), Decoder(decoder_widths)
        self.bn = LatentStats(4 * Z_CHANNELS)

    def encode(self, x: Tensor) -> Tensor:
        mean_z = self.encoder(x).chunk(2, dim=1)[0]
        patched = F.pixel_unshuffle(mean_z, 2)  # (c, ph, pw) channel order, as the reference
        mean, std = self.bn.stats(patched)
        return (patched - mean) / std

    def decode(self, z: Tensor) -> Tensor:
        mean, std = self.bn.stats(z)
        return self.decoder(F.pixel_shuffle(z * std + mean, 2))
