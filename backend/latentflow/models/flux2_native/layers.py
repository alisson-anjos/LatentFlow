"""Shared pieces of the FLUX.2 transformer: positions, normalisation, attention, modulation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def rope(positions: Tensor, dim: int, theta: int) -> Tensor:
    """2x2 rotation matrices for one coordinate axis: (..., n) -> (..., n, dim / 2, 2, 2)."""
    scale = torch.arange(0, dim, 2, dtype=torch.float32, device=positions.device) / dim
    angles = positions.float().unsqueeze(-1) * (1.0 / (theta**scale))
    cos, sin = angles.cos(), angles.sin()
    return torch.stack([cos, -sin, sin, cos], dim=-1).reshape(*angles.shape, 2, 2)


class PositionEmbedder(nn.Module):
    def __init__(self, axes_dim: tuple[int, ...], theta: int) -> None:
        super().__init__()
        self.axes_dim, self.theta = axes_dim, theta

    def forward(self, ids: Tensor) -> Tensor:
        parts = [rope(ids[..., axis], dim, self.theta) for axis, dim in enumerate(self.axes_dim)]
        return torch.cat(parts, dim=-3).unsqueeze(1)


def apply_rope(x: Tensor, rotations: Tensor) -> Tensor:
    pairs = x.float().reshape(*x.shape[:-1], -1, 1, 2)
    rotated = rotations[..., 0] * pairs[..., 0] + rotations[..., 1] * pairs[..., 1]
    return rotated.reshape(x.shape).type_as(x)


def timestep_embedding(t: Tensor, dim: int, max_period: int = 10000, time_factor: float = 1000.0) -> Tensor:
    half = dim // 2
    frequencies = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = time_factor * t.float()[:, None] * frequencies[None]
    return torch.cat([args.cos(), args.sin()], dim=-1).to(t.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.scale


class QKNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        return self.query_norm(q).to(v.dtype), self.key_norm(k).to(v.dtype)


def split_heads(qkv: Tensor, heads: int) -> tuple[Tensor, Tensor, Tensor]:
    """(B, L, 3 * H * D) -> three (B, H, L, D) tensors."""
    batch, length, _ = qkv.shape
    q, k, v = qkv.reshape(batch, length, 3, heads, -1).permute(2, 0, 3, 1, 4)
    return q, k, v


def attention(q: Tensor, k: Tensor, v: Tensor, rotations: Tensor) -> Tensor:
    out = F.scaled_dot_product_attention(apply_rope(q, rotations), apply_rope(k, rotations), v)
    return out.transpose(1, 2).flatten(2)


class GatedSiLU(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        gate, value = x.chunk(2, dim=-1)
        return F.silu(gate) * value


class Modulation(nn.Module):
    """Predicts (shift, scale, gate) triples from the timestep vector."""

    def __init__(self, dim: int, sets: int) -> None:
        super().__init__()
        self.sets = sets
        self.lin = nn.Linear(dim, 3 * sets * dim, bias=False)

    def forward(self, vec: Tensor) -> list[tuple[Tensor, ...]]:
        chunks = self.lin(F.silu(vec))[:, None, :].chunk(3 * self.sets, dim=-1)
        return [chunks[i : i + 3] for i in range(0, len(chunks), 3)]
