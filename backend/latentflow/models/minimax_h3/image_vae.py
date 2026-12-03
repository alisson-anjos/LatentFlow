"""MiniMax-H3-Image autoencoder: the video encoder run on a single frame and a transformer decoder.

For one frame the causal 3D convolutions reduce to 2D convolutions with the last temporal slice of the kernel
(the earlier frames are zero padding); the stored tensors keep their 3D shapes. Pixels are ImageNet-normalised
RGB; large pictures are processed in blended tiles, as the released pipeline does."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.core.cancel import check
from latentflow.models.common.layers import rotate

LATENT_CHANNELS = 24
RATIO = 16
TILE, OVERLAP = 256, 64
PIXEL_MEAN, PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
LATENT_MEAN = (
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075, -0.2727581858634949,
    -1.3675414323806763, -0.2553254961967468, -0.26907554268836975, -0.5376840829849243, -0.0464097298681736,
    0.6657370328903198, 0.19690127670764923, -0.5460608005523682, -0.4035342037677765, -0.23683024942874908,
    0.25928452610969543, -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264)
LATENT_STD = (
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037, 1.5636216402053833,
    2.194143533706665, 0.9653137922286987, 1.0569885969161987, 0.841948926448822, 0.7729952931404114,
    1.8955937623977661, 0.946841835975647, 0.7996809482574463, 0.44988900423049927, 0.7197399735450745,
    0.6936293244361877, 2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523)


class FrameConv(nn.Conv3d):
    """A causal 3D convolution applied to a single frame, given and returned as (B, C, H, W)."""

    def __init__(self, inputs: int, outputs: int, kernel: int = 3, stride: int = 1) -> None:
        super().__init__(inputs, outputs, kernel)
        self.step = stride

    def forward(self, x: Tensor) -> Tensor:
        weight = self.weight[:, :, -1]
        if self.kernel_size[0] > 1:
            pad = (1, 1, 1, 1) if self.step == 1 else (0, 1, 0, 1)
            x = F.pad(x, pad, mode="reflect")
        return F.conv2d(x, weight, self.bias, stride=self.step)


class ResnetBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.GroupNorm(32, inputs, eps=1e-6), nn.GroupNorm(32, outputs, eps=1e-6)
        self.conv1, self.conv2 = FrameConv(inputs, outputs), FrameConv(outputs, outputs)
        if inputs != outputs:
            self.nin_shortcut = FrameConv(inputs, outputs, kernel=1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))
        return (self.nin_shortcut(x) if hasattr(self, "nin_shortcut") else x) + h


class Downsample(nn.Module):
    def __init__(self, channels: int, stride: int) -> None:
        super().__init__()
        self.conv = FrameConv(channels, channels, stride=stride)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Encoder(nn.Module):
    def __init__(self, widths: tuple[int, ...], blocks: int, downsampled: int) -> None:
        super().__init__()
        self.conv_in = FrameConv(3, widths[0])
        self.down = nn.ModuleList()
        previous = widths[0]
        for index, width in enumerate(widths):
            level = nn.Module()
            level.block = nn.ModuleList(ResnetBlock(previous if i == 0 else width, width) for i in range(blocks))
            if index < downsampled:
                level.downsample = Downsample(width, 2)
            self.down.append(level)
            previous = width
        self.norm_out = nn.GroupNorm(32, widths[-1], eps=1e-6)
        self.conv_out = FrameConv(widths[-1], 2 * LATENT_CHANNELS)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv_in(x)
        for level in self.down:
            check()
            for block in level.block:
                h = block(h)
            if hasattr(level, "downsample"):
                h = level.downsample(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class DecoderAttention(nn.Module):
    def __init__(self, width: int, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.to_qkv = nn.Linear(width, 3 * width)
        self.to_out = nn.Linear(width, width)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        batch, rows, _ = x.shape
        q, k, v = self.to_qkv(x).view(batch, rows, -1, 3 * self.head_dim).chunk(3, dim=-1)
        q, k = (F.rms_norm(t, (self.head_dim,), eps=1e-5) for t in (q, k))
        turned = cos.shape[-1]
        q = torch.cat((rotate(q[..., :turned], cos.to(q.dtype), sin.to(q.dtype)), q[..., turned:]), dim=-1)
        k = torch.cat((rotate(k[..., :turned], cos.to(k.dtype), sin.to(k.dtype)), k[..., turned:]), dim=-1)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.to_out(out.transpose(1, 2).reshape(batch, rows, -1))


class DecoderFeedForward(nn.Module):
    def __init__(self, width: int, multiple: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(width, 2 * multiple * width)
        self.w2 = nn.Linear(multiple * width, width)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * value)


class DecoderBlock(nn.Module):
    def __init__(self, width: int, head_dim: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.RMSNorm(width, eps=1e-5), nn.RMSNorm(width, eps=1e-5)
        self.attn = DecoderAttention(width, head_dim)
        self.ff = DecoderFeedForward(width, 4)
        self.scale1, self.scale2 = nn.Parameter(torch.zeros(width)), nn.Parameter(torch.zeros(width))

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x), cos, sin) * self.scale1
        return x + self.ff(self.norm2(x)) * self.scale2


class Decoder(nn.Module):
    """One token per latent pixel, plus register tokens; every token becomes a 16 x 16 patch."""

    def __init__(self, layers: int, width: int, head_dim: int, registers: int = 4) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.x_embedder = nn.Linear(LATENT_CHANNELS, width)
        self.register_tokens = nn.Parameter(torch.zeros(1, registers, width))
        self.transformer_blocks = nn.ModuleList(DecoderBlock(width, head_dim) for _ in range(layers))
        self.norm_out = nn.LayerNorm(width, eps=1e-5)
        self.proj_out = nn.Linear(width, 3 * RATIO * RATIO)

    def angles(self, rows: int, cols: int, suffix: int, device: torch.device) -> tuple[Tensor, Tensor]:
        half = self.head_dim // 2
        inverse = 1 / 100.0 ** torch.arange(0, 1, 4 / half, dtype=torch.float32, device=device)
        axes = [2.0 * (torch.arange(0.5, n, device=device) / n) - 1.0 for n in (rows, cols)]
        ids = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(rows * cols, 2)
        ids = torch.cat((ids, ids.new_zeros(suffix, 2)))
        angles = (2.0 * math.pi * ids[:, :, None] * inverse).flatten(1).tile(2)[None, :, None, :]
        return angles.cos(), angles.sin()

    def forward(self, z: Tensor) -> Tensor:
        batch, channels, rows, cols = z.shape
        x = self.x_embedder(z.permute(0, 2, 3, 1).reshape(batch, rows * cols, channels))
        registers = self.register_tokens.expand(batch, -1, -1).to(x.dtype)
        x = torch.cat((x, registers, torch.zeros_like(x[:, :1])), dim=1)
        cos, sin = self.angles(rows, cols, registers.shape[1] + 1, z.device)
        for block in self.transformer_blocks:
            x = block(x, cos, sin)
        x = self.proj_out(self.norm_out(x))[:, : rows * cols]
        x = x.view(batch, rows, cols, 3, RATIO, RATIO).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(batch, 3, rows * RATIO, cols * RATIO)


def tile_layout(length: int, tile: int = TILE, minimum: int = OVERLAP) -> tuple[list[int], int, list[int]]:
    """Start positions, tile size and overlaps (spread in latent-aligned steps) covering ``length`` pixels."""
    if tile >= length:
        return [0], length, []
    count = math.ceil(length / tile)
    while tile * count - minimum * (count - 1) - length < 0:
        count += 1
    overlaps = [minimum] * (count - 1)
    for i in range((tile * count - sum(overlaps) - length) // RATIO):
        overlaps[i % (count - 1)] += RATIO
    starts = [0]
    for overlap in overlaps:
        starts.append(starts[-1] + tile - overlap)
    return starts, tile, overlaps


def _blend(a: Tensor, b: Tensor, extent: int, dim: int) -> Tensor:
    extent = min(a.shape[dim], b.shape[dim], extent)
    shape = [1] * a.ndim
    shape[dim] = extent
    ramp = (torch.arange(extent, device=b.device, dtype=b.dtype) / extent).view(shape)
    mixed = a.narrow(dim, a.shape[dim] - extent, extent) * (1 - ramp) + b.narrow(dim, 0, extent) * ramp
    return torch.cat((mixed, b.narrow(dim, extent, b.shape[dim] - extent)), dim=dim)


def stitch(tiles: list[list[Tensor]], down: list[int], across: list[int]) -> Tensor:
    rows = []
    for i, row in enumerate(tiles):
        pieces = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = _blend(tiles[i - 1][j], tile, down[i - 1], -2)
            if j > 0:
                tile = _blend(row[j - 1], tile, across[j - 1], -1)
            if i < len(tiles) - 1:
                tile = tile[..., : -down[i], :]
            if j < len(row) - 1:
                tile = tile[..., : -across[j]]
            pieces.append(tile)
        rows.append(torch.cat(pieces, dim=-1))
    return torch.cat(rows, dim=-2)


class ImageAutoEncoder(nn.Module):
    """``encode``: normalised pixels (B, 3, H, W) -> posterior mean and deviation; ``decode``: raw latents ->
    normalised pixels. The latent statistics are applied by :func:`normalise` / :func:`denormalise`."""

    def __init__(self, widths: tuple[int, ...] = (128, 256, 256, 512, 512, 1024), blocks: int = 2,
                 downsampled: int = 4, decoder_layers: int = 24, decoder_width: int = 1024, head_dim: int = 64) -> None:
        super().__init__()
        self.encoder = Encoder(widths, blocks, downsampled)
        self.quant_conv = FrameConv(2 * LATENT_CHANNELS, 2 * LATENT_CHANNELS, kernel=1)
        self.post_quant_conv = nn.Conv2d(LATENT_CHANNELS, LATENT_CHANNELS, 1)
        self.decoder = Decoder(decoder_layers, decoder_width, head_dim)

    def encode(self, x: Tensor, tiling: bool = True) -> tuple[Tensor, Tensor]:
        if not tiling:
            moments = self.quant_conv(self.encoder(x))
        else:
            ys, th, down = tile_layout(x.shape[-2])
            xs, tw, across = tile_layout(x.shape[-1])
            tiles = [[self.quant_conv(self.encoder(x[..., i : i + th, j : j + tw])) for j in xs] for i in ys]
            moments = stitch(tiles, [o // RATIO for o in down], [o // RATIO for o in across])
        mean, log_variance = moments.chunk(2, dim=1)
        return mean, torch.exp(0.5 * log_variance.clamp(-30.0, 20.0))

    def decode(self, z: Tensor, tiling: bool = True) -> Tensor:
        if not tiling:
            return self.decoder(self.post_quant_conv(z))
        ys, th, down = tile_layout(z.shape[-2] * RATIO)
        xs, tw, across = tile_layout(z.shape[-1] * RATIO)
        tiles = []
        for i in ys:
            row = []
            for j in xs:
                check()
                part = z[..., i // RATIO : (i + th) // RATIO, j // RATIO : (j + tw) // RATIO]
                row.append(self.decoder(self.post_quant_conv(part)))
            tiles.append(row)
        return stitch(tiles, down, across)


def _channels(values: tuple[float, ...], like: Tensor) -> Tensor:
    return torch.tensor(values, device=like.device, dtype=torch.float32).view(1, -1, 1, 1)


def to_pixels(rgb: Tensor) -> Tensor:
    """RGB in [0, 1] -> the normalised space of the autoencoder."""
    return (rgb - _channels(PIXEL_MEAN, rgb)) / _channels(PIXEL_STD, rgb)


def to_rgb(pixels: Tensor) -> Tensor:
    return pixels.float() * _channels(PIXEL_STD, pixels) + _channels(PIXEL_MEAN, pixels)


def normalise(latent: Tensor) -> Tensor:
    return (latent.float() - _channels(LATENT_MEAN, latent)) / _channels(LATENT_STD, latent)


def denormalise(latent: Tensor) -> Tensor:
    return latent.float() * _channels(LATENT_STD, latent) + _channels(LATENT_MEAN, latent)
