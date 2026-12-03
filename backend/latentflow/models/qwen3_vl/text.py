"""The Qwen3-VL language model: interleaved 3D rotary positions, deepstack injection and a key/value cache."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.core.cancel import check
from latentflow.models.common.layers import GatedMLP, RMSNorm, rotate
from latentflow.models.qwen3_vl.config import TextConfig

Cache = list  # one (keys, values) pair per layer


class Attention(nn.Module):
    def __init__(self, c: TextConfig) -> None:
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.num_heads * c.head_dim, c.hidden_size, bias=False)
        self.q_norm, self.k_norm = RMSNorm(c.head_dim, c.rms_eps), RMSNorm(c.head_dim, c.rms_eps)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, past: tuple[Tensor, Tensor] | None) -> tuple[Tensor, tuple]:
        batch, length, _ = x.shape
        c = self.c

        def heads(t: Tensor, count: int) -> Tensor:
            return t.reshape(batch, length, count, c.head_dim)

        q = self.q_norm(heads(self.q_proj(x), c.num_heads)).transpose(1, 2)
        k = self.k_norm(heads(self.k_proj(x), c.num_kv_heads)).transpose(1, 2)
        v = heads(self.v_proj(x), c.num_kv_heads).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if past is not None:
            k, v = torch.cat((past[0], k), dim=2), torch.cat((past[1], v), dim=2)
        stored = (k, v)
        repeat = c.num_heads // c.num_kv_heads
        k, v = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)
        # the whole prompt is processed causally; afterwards one new token sees everything before it
        out = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        return self.o_proj(out.transpose(1, 2).reshape(batch, length, -1)), stored


class DecoderLayer(nn.Module):
    def __init__(self, c: TextConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden_size, c.rms_eps)
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.rms_eps)
        self.mlp = GatedMLP(c.hidden_size, c.intermediate_size)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, past: tuple | None) -> tuple[Tensor, tuple]:
        attended, stored = self.self_attn(self.input_layernorm(x), cos, sin, past)
        x = x + attended
        return x + self.mlp(self.post_attention_layernorm(x)), stored


def rotary(c: TextConfig, positions: Tensor) -> tuple[Tensor, Tensor]:
    """``positions`` is (3, length): time, row, column. Their frequencies are interleaved T H W T H W ..."""
    device = positions.device
    inverse = 1.0 / c.rope_theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float32, device=device) / c.head_dim)
    angles = positions[:, :, None].float() * inverse
    mixed = angles[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        index = slice(offset, c.mrope_section[axis] * 3, 3)
        mixed[:, index] = angles[axis][:, index]
    mixed = torch.cat((mixed, mixed), dim=-1)
    return mixed.cos()[None, None], mixed.sin()[None, None]


class LanguageModel(nn.Module):
    def __init__(self, c: TextConfig) -> None:
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(c) for _ in range(c.num_layers))
        self.norm = RMSNorm(c.hidden_size, c.rms_eps)

    def forward(self, embeddings: Tensor, positions: Tensor, cache: Cache | None = None, image_mask: Tensor | None = None,
                deepstack: list[Tensor] | None = None, keep: bool = True) -> tuple[Tensor, Cache, list[Tensor]]:
        """Returns the normalised last hidden state, the new cache and each layer's output
        (both empty with ``keep=False``, for one pass encoders)."""
        cos, sin = rotary(self.config, positions)  # kept in float32
        x, stored, states = embeddings, [], []
        for index, layer in enumerate(self.layers):
            check()
            x, kept = layer(x, cos, sin, None if cache is None else cache[index])
            if keep:
                stored.append(kept)
            if deepstack is not None and index < len(deepstack):
                x = x.clone()
                x[0, image_mask] = x[0, image_mask] + deepstack[index].to(x.dtype)
            if keep:
                states.append(x)
        return self.norm(x), stored, states
