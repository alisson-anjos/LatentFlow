"""The encoder of the MiniMax-H3 audio autoencoder (32 kHz, 800 samples per latent step, 32 channels), in the
layout with fused weight normalisation that Comfy-Org publishes. Each stereo channel is encoded on its own."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

SAMPLE_RATE = 32000
HOP = 800
CHANNELS = 32
#: the transformer runs on 40 audio steps per second
STEPS_PER_SECOND = SAMPLE_RATE / HOP


class Snake(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: Tensor) -> Tensor:
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)


class ResidualUnit(nn.Module):
    def __init__(self, width: int, dilation: int) -> None:
        super().__init__()
        self.block = nn.Sequential(Snake(width), nn.Conv1d(width, width, 7, dilation=dilation, padding=3 * dilation),
                                   Snake(width), nn.Conv1d(width, width, 1))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class EncoderBlock(nn.Module):
    def __init__(self, width: int, stride: int) -> None:
        super().__init__()
        half = width // 2
        self.block = nn.Sequential(ResidualUnit(half, 1), ResidualUnit(half, 3), ResidualUnit(half, 9), Snake(half),
                                   nn.Conv1d(half, width, 2 * stride, stride=stride, padding=math.ceil(stride / 2)))

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, width: int, strides: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Conv1d(1, width, 7, padding=3)]
        for stride in strides:
            width *= 2
            layers.append(EncoderBlock(width, stride))
        layers += [Snake(width), nn.Conv1d(width, width, 3, padding=1)]
        self.block = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class CausalProjection(nn.Module):
    """Causal self attention that averages its heads and pools down to the latent width."""

    def __init__(self, width: int, out: int, heads: int) -> None:
        super().__init__()
        self.heads, self.out = heads, out
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(out, out)
        self.q_bias, self.zero_k_bias, self.v_bias = (nn.Parameter(torch.zeros(width)) for _ in range(3))

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.reshape(batch, length, self.heads, -1).transpose(1, 2)
                   for t in (q + self.q_bias, k + self.zero_k_bias, v + self.v_bias))
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True).mean(dim=1)
        return self.proj(F.adaptive_avg_pool1d(mixed, self.out))


class GatedMlp(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.w0, self.w1 = nn.Linear(width, 2 * width), nn.Linear(width, 2 * width)
        self.w2 = nn.Linear(2 * width, width)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        return self.w2(F.gelu(self.w0(x), approximate="tanh") * self.w1(x))


class Projection(nn.Module):
    def __init__(self, width: int, out: int, heads: int) -> None:
        super().__init__()
        self.norm1, self.norm3, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width), nn.LayerNorm(out)
        self.attn = CausalProjection(width, out, heads)
        self.proj = nn.Linear(width, out)
        self.mlp = GatedMlp(out)

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj(self.norm3(x)) + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class AudioEncoder(nn.Module):
    def __init__(self, width: int = 64, strides: tuple[int, ...] = (2, 4, 4, 5, 5)) -> None:
        super().__init__()
        latent = width * 2 ** len(strides)
        self.hop = math.prod(strides)
        self.encoder = Encoder(width, strides)
        self.pre_block = Projection(latent, CHANNELS, 8)
        self.mean_proj = nn.Conv1d(CHANNELS, CHANNELS, 1)
        self.latents_mean = nn.Parameter(torch.zeros(CHANNELS), requires_grad=False)
        self.latents_std = nn.Parameter(torch.ones(CHANNELS), requires_grad=False)

    def forward(self, waveform: Tensor) -> Tensor:
        """(channels, samples) in [-1, 1] at 32 kHz -> normalised latent (channels, 32, steps)."""
        length = waveform.shape[-1]
        x = F.pad(waveform[:, None], (0, math.ceil(length / self.hop) * self.hop - length))
        z = self.pre_block(self.encoder(x).transpose(1, 2)).transpose(1, 2)
        mean = self.mean_proj(z)
        return (mean.float() - self.latents_mean.view(1, -1, 1)) / self.latents_std.view(1, -1, 1)
