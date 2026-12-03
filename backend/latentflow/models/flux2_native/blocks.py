"""FLUX.2 double stream (separate image / text weights) and single stream blocks."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from latentflow.models.flux2_native.layers import GatedSiLU, QKNorm, attention, split_heads


def _norm(hidden: int) -> nn.LayerNorm:
    return nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)


class SelfAttention(nn.Module):
    def __init__(self, hidden: int, heads: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(hidden, hidden * 3, bias=False)
        self.norm = QKNorm(hidden // heads)
        self.proj = nn.Linear(hidden, hidden, bias=False)


def _mlp(hidden: int, inner: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(hidden, inner * 2, bias=False), GatedSiLU(), nn.Linear(inner, hidden, bias=False))


class DoubleStreamBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.heads = heads
        inner = int(hidden * mlp_ratio)
        self.img_norm1, self.img_norm2 = _norm(hidden), _norm(hidden)
        self.txt_norm1, self.txt_norm2 = _norm(hidden), _norm(hidden)
        self.img_attn, self.txt_attn = SelfAttention(hidden, heads), SelfAttention(hidden, heads)
        self.img_mlp, self.txt_mlp = _mlp(hidden, inner), _mlp(hidden, inner)

    def _qkv(self, x: Tensor, norm: nn.Module, attn: SelfAttention, mod: tuple[Tensor, ...]):
        shift, scale, _ = mod
        q, k, v = split_heads(attn.qkv((1 + scale) * norm(x) + shift), self.heads)
        q, k = attn.norm(q, k, v)
        return q, k, v

    @staticmethod
    def _residual(x: Tensor, attended: Tensor, attn: SelfAttention, norm: nn.Module, mlp: nn.Module, mods) -> Tensor:
        (_, _, gate), (shift2, scale2, gate2) = mods
        x = x + gate * attn.proj(attended)
        return x + gate2 * mlp((1 + scale2) * norm(x) + shift2)

    def forward(self, img: Tensor, txt: Tensor, rotations: Tensor, img_mods, txt_mods) -> tuple[Tensor, Tensor]:
        text = self._qkv(txt, self.txt_norm1, self.txt_attn, txt_mods[0])
        image = self._qkv(img, self.img_norm1, self.img_attn, img_mods[0])
        q, k, v = (torch.cat(pair, dim=2) for pair in zip(text, image))  # text first, as the positions
        out = attention(q, k, v, rotations)
        split = txt.shape[1]
        img = self._residual(img, out[:, split:], self.img_attn, self.img_norm2, self.img_mlp, img_mods)
        txt = self._residual(txt, out[:, :split], self.txt_attn, self.txt_norm2, self.txt_mlp, txt_mods)
        return img, txt


class SingleStreamBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.hidden, self.heads = hidden, heads
        self.inner = int(hidden * mlp_ratio)
        self.linear1 = nn.Linear(hidden, hidden * 3 + self.inner * 2, bias=False)
        self.linear2 = nn.Linear(hidden + self.inner, hidden, bias=False)
        self.norm = QKNorm(hidden // heads)
        self.pre_norm = _norm(hidden)
        self.mlp_act = GatedSiLU()

    def forward(self, x: Tensor, rotations: Tensor, mod: tuple[Tensor, ...]) -> Tensor:
        shift, scale, gate = mod
        qkv, mlp = torch.split(self.linear1((1 + scale) * self.pre_norm(x) + shift), [3 * self.hidden, self.inner * 2], dim=-1)
        q, k, v = split_heads(qkv, self.heads)
        q, k = self.norm(q, k, v)
        return x + gate * self.linear2(torch.cat((attention(q, k, v, rotations), self.mlp_act(mlp)), dim=2))
