"""Rotary positions, gated attention, feed forward and the shared time modulation of LTX-2."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

EPS = 1e-6
Angles = tuple[Tensor, Tensor]  # cosines and sines, (batch, heads, tokens, head size / 2)


def rms(x: Tensor) -> Tensor:
    """RMS normalisation without a weight."""
    return F.rms_norm(x, (x.shape[-1],), eps=EPS)


@lru_cache(maxsize=8)
def _frequencies(axes: int, width: int, theta: float = 10000.0) -> Tensor:
    grid = np.power(theta, np.linspace(0.0, 1.0, width // (2 * axes), dtype=np.float64))
    return torch.tensor(grid * math.pi / 2, dtype=torch.float32)


def angles(positions: Tensor, width: int, heads: int, max_positions: tuple[int, ...]) -> Angles:
    """``positions``: (batch, axes, tokens) or (batch, axes, tokens, 2) bounds, whose middle is used."""
    if positions.dim() == 4:
        positions = (positions[..., 0] + positions[..., 1]) / 2.0
    fraction = torch.stack([positions[:, i].float() / maximum for i, maximum in enumerate(max_positions)], dim=-1)
    frequencies = _frequencies(len(max_positions), width).to(fraction.device)
    turned = (frequencies * (fraction.unsqueeze(-1) * 2 - 1)).transpose(-1, -2).flatten(2)
    padding = width // 2 - turned.shape[-1]
    cos, sin = turned.cos(), turned.sin()
    if padding:
        cos = torch.cat((torch.ones_like(cos[:, :, :padding]), cos), dim=-1)
        sin = torch.cat((torch.zeros_like(sin[:, :, :padding]), sin), dim=-1)
    batch, tokens = cos.shape[:2]
    return tuple(t.reshape(batch, tokens, heads, -1).transpose(1, 2) for t in (cos, sin))


def turn(x: Tensor, positions: Angles) -> Tensor:
    """``x``: (batch, tokens, heads, head size). The first half of every head pairs with the second."""
    cos, sin = (t.transpose(1, 2).to(x.dtype) for t in positions)
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


class Attention(nn.Module):
    """RMS normalised queries and keys, split rotary positions, and an optional gate per head."""

    def __init__(self, width: int, heads: int, head_dim: int, context: int | None = None, gated: bool = True) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        inner = heads * head_dim
        context = context or width
        self.q_norm, self.k_norm = nn.RMSNorm(inner, eps=EPS), nn.RMSNorm(inner, eps=EPS)
        self.to_q = nn.Linear(width, inner)
        self.to_k, self.to_v = nn.Linear(context, inner), nn.Linear(context, inner)
        self.to_gate_logits = nn.Linear(width, heads) if gated else None
        self.to_out = nn.ModuleList([nn.Linear(inner, width)])

    def forward(self, x: Tensor, context: Tensor | None = None, positions: Angles | None = None,
                key_positions: Angles | None = None) -> Tensor:
        source = x if context is None else context
        batch = x.shape[0]
        shape = lambda t: t.view(batch, -1, self.heads, self.head_dim)
        q = shape(self.q_norm(self.to_q(x)))
        k = shape(self.k_norm(self.to_k(source)))
        v = shape(self.to_v(source))
        if positions is not None:
            q = turn(q, positions)
            k = turn(k, key_positions or positions)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2).to(q.dtype), v.transpose(1, 2).to(q.dtype))
        out = out.transpose(1, 2)
        if self.to_gate_logits is not None:  # twice a sigmoid, so zero logits leave the head unchanged
            out = out * (2.0 * torch.sigmoid(self.to_gate_logits(x))).unsqueeze(-1).to(out.dtype)
        return self.to_out[0](out.reshape(batch, x.shape[1], -1))


class _Gelu(nn.Module):
    def __init__(self, width: int, inner: int, bias: bool) -> None:
        super().__init__()
        self.proj = nn.Linear(width, inner, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(nn.Module):
    def __init__(self, width: int, multiple: int = 4, bias: bool = True) -> None:
        super().__init__()
        self.net = nn.ModuleList([_Gelu(width, multiple * width, bias), nn.Identity(), nn.Linear(multiple * width, width, bias=bias)])

    def forward(self, x: Tensor) -> Tensor:
        return self.net[2](self.net[0](x))


def sinusoid(values: Tensor, width: int = 256) -> Tensor:
    """Cosines then sines."""
    half = width // 2
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=values.device) / half)
    turned = values.float()[:, None] * frequencies[None]
    return torch.cat((turned.cos(), turned.sin()), dim=-1)


class _TimestepMlp(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear_1, self.linear_2 = nn.Linear(256, width), nn.Linear(width, width)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class _Embedding(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.timestep_embedder = _TimestepMlp(width)


class SharedModulation(nn.Module):
    """One time embedding and one projection into the modulation values every block reads."""

    def __init__(self, width: int, values: int) -> None:
        super().__init__()
        self.width, self.values = width, values
        self.emb = _Embedding(width)
        self.linear = nn.Linear(width, values * width)

    def forward(self, times: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        """``times``: (batch, tokens) already scaled. Returns (batch, tokens, values, width) and the embedding
        (batch, tokens, width); identical tokens are computed once and broadcast."""
        if times.shape[1] > 1 and bool((times == times[:, :1]).all()):
            times = times[:, :1]
        batch, tokens = times.shape
        embedded = self.emb.timestep_embedder(sinusoid(times.reshape(-1)).to(dtype))
        projected = self.linear(F.silu(embedded))
        return projected.view(batch, tokens, self.values, self.width), embedded.view(batch, tokens, self.width)
