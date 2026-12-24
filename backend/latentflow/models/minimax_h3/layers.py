"""Building blocks shared by the MiniMax-H3 transformers (image and video). One packed sequence of rows,
no batch dimension."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.models.common.layers import RMSNorm, rotate

MODALITIES = 3  # rows of the modulation table per time step: picture, text, audio
EPS = 1e-5
Angles = tuple[Tensor, Tensor]


def rotary(positions: Tensor, frequencies: int = 16) -> Angles:
    """``positions`` is (rows, 3): time, height, width. Returns cosines and sines of shape (rows, 1, 6 * frequencies)."""
    inverse = 1.0 / (10000.0 ** (torch.arange(frequencies, dtype=torch.float32, device=positions.device) / frequencies))
    half = (positions.float()[:, :, None] * inverse).flatten(1)
    angles = torch.cat((half, half), dim=-1)[:, None, :]
    return angles.cos(), angles.sin()


class Attention(nn.Module):
    """Full attention over the sequence; the fused projection is laid out as (3, heads, head size)."""

    def __init__(self, width: int, heads: int, head_dim: int) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.qkv_proj = nn.Linear(width, 3 * heads * head_dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(head_dim, EPS), RMSNorm(head_dim, EPS)
        self.out_proj = nn.Linear(heads * head_dim, width, bias=False)

    def forward(self, x: Tensor, angles: Angles | None) -> Tensor:
        rows = x.shape[0]
        q, k, v = self.qkv_proj(x).view(rows, 3, self.heads, self.head_dim).unbind(1)
        q, k = self.q_norm(q), self.k_norm(k)
        if angles is not None:
            cos, sin = angles
            turned = cos.shape[-1]  # the remaining part of every head is not rotated
            q = torch.cat((rotate(q[..., :turned], cos, sin), q[..., turned:]), dim=-1)
            k = torch.cat((rotate(k[..., :turned], cos, sin), k[..., turned:]), dim=-1)
        out = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
        return self.out_proj(out[0].transpose(0, 1).reshape(rows, -1))


class MLP(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, 2 * hidden, bias=False)
        self.fc2 = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * up)


class CurveModulation(nn.Module):
    """Modulation read from a few time coordinates (the "pruned" checkpoints replace the large time embedding)."""

    def __init__(self, width: int, coordinates: int, chunks: int, modalities: int) -> None:
        super().__init__()
        self.width, self.chunks = width, chunks
        self.linear = nn.Linear(coordinates, chunks * width * modalities)

    def forward(self, time: Tensor) -> tuple[Tensor, ...]:
        layer, time = self.linear, time.float()
        if isinstance(layer, nn.Linear):
            table = F.linear(time, layer.weight.float(), layer.bias.float())
        else:  # a LoRA wraps it; the frozen layer is still read in full precision
            table = F.linear(time, layer.base.weight.float(), layer.base.bias.float())
            if layer.enabled:
                table = table + layer.delta_output(time)
        return table.reshape(-1, self.chunks * self.width).chunk(self.chunks, dim=-1)


def curve_coordinates(table: Tensor, times: Tensor) -> Tensor:
    """Linear interpolation in the stored time curve; ``times`` in [0, 1] where 1 is clean."""
    table = table.float()
    position = times.float().clamp(0.0, 1.0) * (table.shape[0] - 1)
    low = position.floor().long().clamp(max=table.shape[0] - 2)
    return torch.lerp(table[low], table[low + 1], (position - low)[:, None])


class RefinerBlock(nn.Module):
    def __init__(self, width: int, heads: int, head_dim: int, hidden: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(width, EPS), RMSNorm(width, EPS)
        self.attn = Attention(width, heads, head_dim)
        self.mlp = MLP(width, hidden)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x), None)
        return x + self.mlp(self.norm2(x))


class TokenRefiner(nn.Module):
    def __init__(self, layers: int, width: int, heads: int, head_dim: int, hidden: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(RefinerBlock(width, heads, head_dim, hidden) for _ in range(layers))
        self.final_norm = RMSNorm(width, EPS)

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)


def modulate(x: Tensor, shift: Tensor, scale: Tensor, index: Tensor) -> Tensor:
    return (x * (1.0 + scale.index_select(0, index)) + shift.index_select(0, index)).to(x.dtype)


class Block(nn.Module):
    def __init__(self, width: int, heads: int, head_dim: int, hidden: int, modulation: nn.Module) -> None:
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(width, EPS), RMSNorm(width, EPS)
        self.attn = Attention(width, heads, head_dim)
        self.mlp = MLP(width, hidden)
        self.adaln_proj = modulation

    def forward(self, x: Tensor, time: Tensor, rows: Tensor, cos: Tensor, sin: Tensor, local=None) -> Tensor:
        """``rows`` picks the modulation (time step and modality) of every row of the sequence."""
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaln_proj(time)
        h = self.attn(modulate(self.norm1(x), shift_a, scale_a, rows), (cos, sin))
        if local is not None:
            start, src, dst, stop, features, visibility = local
            h = self.local_residual(h, src, dst, stop, h[start:src].mean(0), features, visibility)
        x = (x + gate_a.index_select(0, rows) * h).to(x.dtype)
        h = self.mlp(modulate(self.norm2(x), shift_m, scale_m, rows))
        return (x + gate_m.index_select(0, rows) * h).to(x.dtype)
