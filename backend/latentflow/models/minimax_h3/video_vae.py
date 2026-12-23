"""MiniMax-H3 video autoencoder: a causal 3D convolutional encoder and a 3D transformer decoder.

Time is handled in clips of 17 frames that become 5 latent steps; the last 3 steps of the whole video are
dropped, so a video of ``17 n + 5`` frames has ``5 n + 2`` latent steps. Space is processed in blended tiles."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.core.cancel import check
from latentflow.models.minimax_h3.image_vae import (
    LATENT_CHANNELS, LATENT_MEAN, LATENT_STD, PIXEL_MEAN, PIXEL_STD, RATIO, DecoderBlock, stitch, tile_layout)

CLIP, DROPPED, TIME_RATIO = 17, 3, 4
CLIP_TOKENS = math.ceil(CLIP / TIME_RATIO)  # 5
TOKEN_OVERLAP = (-DROPPED) % CLIP_TOKENS  # 2
FRAME_PAD = (-CLIP) % TIME_RATIO  # 3
FRAME_OVERLAP = max(TOKEN_OVERLAP * TIME_RATIO - FRAME_PAD, 0)  # 5


def latent_steps(frames: int) -> int:
    return (frames - 5) // CLIP * CLIP_TOKENS + 2


class CausalConv(nn.Conv3d):
    """Convolution that only looks back in time; space is padded by reflection."""

    def __init__(self, inputs: int, outputs: int, kernel: int = 3, stride: tuple[int, int] = (1, 1)) -> None:
        super().__init__(inputs, outputs, kernel, stride=(stride[0], stride[1], stride[1]))
        self.space_stride = stride[1]

    def forward(self, x: Tensor) -> Tensor:
        if self.kernel_size[0] > 1:
            pad = (1, 1, 1, 1) if self.space_stride == 1 else (0, 1, 0, 1)
            batch, channels, steps, height, width = x.shape
            x = F.pad(x.reshape(batch, channels * steps, height, width), pad, mode="reflect")
            x = x.reshape(batch, channels, steps, *x.shape[-2:])
            x = torch.cat((x.new_zeros(batch, channels, self.kernel_size[0] - 1, *x.shape[-2:]), x), dim=2)
        return super().forward(x)


class FrameNorm(nn.GroupNorm):
    """Group norm over every frame on its own."""

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, steps, height, width = x.shape
        flat = x.transpose(1, 2).reshape(batch * steps, channels, height, width)
        return super().forward(flat).reshape(batch, steps, channels, height, width).transpose(1, 2)


class ResnetBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = FrameNorm(32, inputs, eps=1e-6), FrameNorm(32, outputs, eps=1e-6)
        self.conv1, self.conv2 = CausalConv(inputs, outputs), CausalConv(outputs, outputs)
        if inputs != outputs:
            self.nin_shortcut = CausalConv(inputs, outputs, kernel=1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))
        return (self.nin_shortcut(x) if hasattr(self, "nin_shortcut") else x) + h


class Downsample(nn.Module):
    def __init__(self, channels: int, time: int) -> None:
        super().__init__()
        self.conv = CausalConv(channels, channels, stride=(time, 2))

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Encoder(nn.Module):
    def __init__(self, widths: tuple[int, ...], blocks: int, time: tuple[int, ...]) -> None:
        super().__init__()
        self.conv_in = CausalConv(3, widths[0])
        self.down = nn.ModuleList()
        previous = widths[0]
        for index, width in enumerate(widths):
            level = nn.Module()
            level.block = nn.ModuleList(ResnetBlock(previous if i == 0 else width, width) for i in range(blocks))
            if index < len(time):
                level.downsample = Downsample(width, time[index])
            self.down.append(level)
            previous = width
        self.norm_out = FrameNorm(32, widths[-1], eps=1e-6)
        self.conv_out = CausalConv(widths[-1], 2 * LATENT_CHANNELS)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv_in(x)
        for level in self.down:
            check()
            for block in level.block:
                h = block(h)
            if hasattr(level, "downsample"):
                h = level.downsample(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class Decoder(nn.Module):
    """One token per latent position; each becomes 4 frames of a 16 x 16 patch."""

    def __init__(self, layers: int, width: int, head_dim: int, registers: int = 4) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.x_embedder = nn.Linear(LATENT_CHANNELS, width)
        self.register_tokens = nn.Parameter(torch.zeros(1, registers, width))
        self.transformer_blocks = nn.ModuleList(DecoderBlock(width, head_dim) for _ in range(layers))
        self.norm_out = nn.LayerNorm(width, eps=1e-5)
        self.proj_out = nn.Linear(width, 3 * TIME_RATIO * RATIO * RATIO)

    def angles(self, shape: tuple[int, int, int], suffix: int, device: torch.device) -> tuple[Tensor, Tensor]:
        rotated = int(self.head_dim * 0.75)
        inverse = 1 / 100.0 ** torch.arange(0, 1, 6 / rotated, dtype=torch.float32, device=device)
        axes = [2.0 * (torch.arange(0.5, n, device=device) / n) - 1.0 for n in shape]
        ids = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        ids = torch.cat((ids, ids.new_zeros(suffix, 3)))
        angles = (2.0 * math.pi * ids[:, :, None] * inverse).flatten(1).tile(2)[None, :, None, :]
        return angles.cos(), angles.sin()

    def forward(self, z: Tensor) -> Tensor:
        batch, channels, steps, rows, cols = z.shape
        x = self.x_embedder(z.permute(0, 2, 3, 4, 1).reshape(batch, -1, channels))
        patches = x.shape[1]
        registers = self.register_tokens.expand(batch, -1, -1).to(x.dtype)
        x = torch.cat((x, registers, torch.zeros_like(x[:, :1])), dim=1)
        cos, sin = self.angles((steps, rows, cols), registers.shape[1] + 1, z.device)
        for block in self.transformer_blocks:
            check()
            x = block(x, cos, sin)
        x = self.proj_out(self.norm_out(x))[:, :patches]
        x = x.view(batch, steps, rows, cols, 3, TIME_RATIO, RATIO, RATIO).permute(0, 4, 1, 5, 2, 6, 3, 7)
        return x.reshape(batch, 3, steps * TIME_RATIO, rows * RATIO, cols * RATIO)


def _fade(a: Tensor, b: Tensor, extent: int) -> Tensor:
    """Cross-fade the end of ``a`` into the start of ``b`` along time."""
    extent = min(a.shape[2], b.shape[2], extent)
    ramp = (torch.arange(extent, device=b.device, dtype=b.dtype) / extent).view(1, 1, -1, 1, 1)
    mixed = a[:, :, a.shape[2] - extent :] * (1 - ramp) + b[:, :, :extent] * ramp
    return torch.cat((mixed, b[:, :, extent:]), dim=2)


class VideoAutoEncoder(nn.Module):
    """Normalised pixels (B, 3, T, H, W) <-> raw latents (B, 24, t, H / 16, W / 16)."""

    def __init__(self, widths: tuple[int, ...] = (128, 256, 256, 512, 512, 1024), blocks: int = 2,
                 time: tuple[int, ...] = (1, 2, 2, 1), decoder_layers: int = 36, decoder_width: int = 2048,
                 head_dim: int = 64) -> None:
        super().__init__()
        self.encoder = Encoder(widths, blocks, time)
        self.quant_conv = nn.Conv3d(2 * LATENT_CHANNELS, 2 * LATENT_CHANNELS, 1)
        self.post_quant_conv = nn.Conv3d(LATENT_CHANNELS, LATENT_CHANNELS, 1)
        self.decoder = Decoder(decoder_layers, decoder_width, head_dim)

    def _moments(self, x: Tensor) -> Tensor:
        ys, th, down = tile_layout(x.shape[-2])
        xs, tw, across = tile_layout(x.shape[-1])
        tiles = [[self.quant_conv(self.encoder(x[..., i : i + th, j : j + tw].contiguous())) for j in xs] for i in ys]
        return stitch(tiles, [o // RATIO for o in down], [o // RATIO for o in across])

    def encode_image(self, x: Tensor) -> Tensor:
        """One picture (B, 3, H, W) -> latent mean (B, 24, 1, h, w)."""
        return self._moments(x[:, :, None])[:, :LATENT_CHANNELS, :1]

    def encode_video(self, x: Tensor) -> Tensor:
        """A video (B, 3, T, H, W) -> latent mean."""
        # The released pipeline fills the last clip by repeating its last frame and drops the latent steps of the filling.
        # The encoder only looks back in time, so a last clip of 5 frames gives the kept steps without the filling.
        rest = x.shape[2] % CLIP
        if rest and rest != CLIP - DROPPED * TIME_RATIO:
            x = torch.cat((x, x[:, :, -1:].repeat(1, 1, CLIP - rest, 1, 1)), dim=2)
            rest = 0
        moments = torch.cat([self._moments(x[:, :, i : i + CLIP]) for i in range(0, x.shape[2], CLIP)], dim=2)
        return moments[:, :LATENT_CHANNELS] if rest else moments[:, :LATENT_CHANNELS, :-DROPPED]

    def _decode_tiles(self, z: Tensor) -> Tensor:
        ys, th, down = tile_layout(z.shape[-2] * RATIO)
        xs, tw, across = tile_layout(z.shape[-1] * RATIO)
        tiles = [[self.decoder(self.post_quant_conv(z[..., i // RATIO : (i + th) // RATIO, j // RATIO : (j + tw) // RATIO]))
                  for j in xs] for i in ys]
        return stitch(tiles, down, across)

    def decode_image(self, z: Tensor) -> Tensor:
        """Latent of one picture (B, 24, 1, h, w) -> pixels (B, 3, H, W), the last decoded frame."""
        return self._decode_tiles(z)[:, :, -1]

    def decode_video(self, z: Tensor) -> Tensor:
        total = z.shape[2] + DROPPED
        padding = (CLIP_TOKENS - total % CLIP_TOKENS) % CLIP_TOKENS
        chunks = (total + padding) // CLIP_TOKENS - 1
        length = z.shape[2]
        if padding:
            z = torch.cat((z, z[:, :, -1:].repeat(1, 1, padding, 1, 1)), dim=2)
        decoded_clip = CLIP_TOKENS * TIME_RATIO
        parts: list[Tensor] = []
        held = None
        for index in range(chunks):
            start = index * CLIP_TOKENS
            clip = self._decode_tiles(z[:, :, start : start + CLIP_TOKENS + TOKEN_OVERLAP])
            first = clip[:, :, : min(decoded_clip, clip.shape[2])][:, :, FRAME_PAD:]
            if held is not None:
                first = _fade(held, first, FRAME_OVERLAP)
            parts.append(first)
            held = clip[:, :, decoded_clip : min(2 * decoded_clip, clip.shape[2])][:, :, FRAME_PAD:]
        if held is not None:
            parts.append(held)
        video = torch.cat(parts, dim=2)
        # the repeated latent steps added above decode to frames that are not part of the video
        tail = CLIP % TIME_RATIO
        extra = sum(tail if (length + k) % CLIP_TOKENS == 0 else TIME_RATIO for k in range(padding))
        return video[:, :, : video.shape[2] - extra]


def _channels(values: tuple[float, ...], like: Tensor) -> Tensor:
    return torch.tensor(values, device=like.device, dtype=torch.float32).view(1, -1, 1, 1, 1)


def video_to_pixels(rgb: Tensor) -> Tensor:
    """RGB in [0, 1], (B, 3, T, H, W) -> the normalised space of the autoencoder."""
    return (rgb - _channels(PIXEL_MEAN, rgb)) / _channels(PIXEL_STD, rgb)


def video_to_rgb(pixels: Tensor) -> Tensor:
    return (pixels.float() * _channels(PIXEL_STD, pixels) + _channels(PIXEL_MEAN, pixels)).clamp(0, 1)


def normalise_video(latent: Tensor) -> Tensor:
    return (latent.float() - _channels(LATENT_MEAN, latent)) / _channels(LATENT_STD, latent)


def denormalise_video(latent: Tensor) -> Tensor:
    return latent.float() * _channels(LATENT_STD, latent) + _channels(LATENT_MEAN, latent)
