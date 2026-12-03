"""The Gemma 4 12B text model as LTX-2.5 uses it: the outputs of the embedding and of all 48 layers.

Five layers of local ("sliding") attention alternate with one full layer. The full layers have large heads, a
single key/value head, values equal to the keys before normalisation, and rotate only a quarter of every head.
Prompts are at most 1024 tokens, inside the sliding window, so both kinds are plain causal attention here."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.core.cancel import check
from latentflow.models.common.layers import RMSNorm, rotate

MAX_TOKENS = 1024


@dataclass(frozen=True)
class GemmaConfig:
    vocab_size: int = 262144
    width: int = 3840
    hidden: int = 15360
    layers: int = 48
    full_every: int = 6
    heads: int = 16
    kv_heads: int = 8
    head_dim: int = 256
    full_head_dim: int = 512
    full_kv_heads: int = 1
    local_theta: float = 10_000.0
    full_theta: float = 1_000_000.0
    full_rotated: float = 0.25
    eps: float = 1e-6


class Attention(nn.Module):
    def __init__(self, c: GemmaConfig, full: bool) -> None:
        super().__init__()
        self.full = full
        self.heads = c.heads
        self.head_dim = c.full_head_dim if full else c.head_dim
        self.kv_heads = c.full_kv_heads if full else c.kv_heads
        self.eps = c.eps
        self.q_proj = nn.Linear(c.width, c.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(c.width, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = None if full else nn.Linear(c.width, self.kv_heads * self.head_dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim, c.eps), RMSNorm(self.head_dim, c.eps)
        self.o_proj = nn.Linear(c.heads * self.head_dim, c.width, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        batch, length, _ = x.shape
        shape = lambda t, n: t.view(batch, length, n, self.head_dim)
        q = rotate(self.q_norm(shape(self.q_proj(x), self.heads)), cos, sin)
        keys = shape(self.k_proj(x), self.kv_heads)
        values = keys if self.v_proj is None else shape(self.v_proj(x), self.kv_heads)
        k = rotate(self.k_norm(keys), cos, sin)
        v = F.rms_norm(values.float(), (self.head_dim,), eps=self.eps).to(x.dtype)  # normalised without a weight
        repeat = self.heads // self.kv_heads
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2).repeat_interleave(repeat, 1),
                                             v.transpose(1, 2).repeat_interleave(repeat, 1), is_causal=True, scale=1.0)
        return self.o_proj(out.transpose(1, 2).reshape(batch, length, -1))


class Mlp(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(width, hidden, bias=False), nn.Linear(width, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c: GemmaConfig, full: bool) -> None:
        super().__init__()
        self.full = full
        self.self_attn = Attention(c, full)
        self.mlp = Mlp(c.width, c.hidden)
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(c.width, c.eps), RMSNorm(c.width, c.eps)
        self.pre_feedforward_layernorm, self.post_feedforward_layernorm = RMSNorm(c.width, c.eps), RMSNorm(c.width, c.eps)
        self.layer_scalar = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.post_attention_layernorm(self.self_attn(self.input_layernorm(x), cos, sin))
        x = x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))
        return x * self.layer_scalar.to(x.dtype)


def _rotary(length: int, head_dim: int, theta: float, rotated: float, device: torch.device) -> tuple[Tensor, Tensor]:
    """Angles for the first ``rotated`` part of the frequencies; the rest stay zero (no rotation)."""
    count = int(rotated * head_dim // 2)
    inverse = 1.0 / theta ** (torch.arange(0, 2 * count, 2, dtype=torch.float32, device=device) / head_dim)
    inverse = torch.cat((inverse, inverse.new_zeros(head_dim // 2 - count)))
    angles = torch.arange(length, dtype=torch.float32, device=device)[:, None] * inverse
    angles = torch.cat((angles, angles), dim=-1)[None, :, None, :]
    return angles.cos(), angles.sin()


class GemmaTextModel(nn.Module):
    def __init__(self, c: GemmaConfig = GemmaConfig()) -> None:
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c.vocab_size, c.width)
        self.layers = nn.ModuleList(Layer(c, (i + 1) % c.full_every == 0) for i in range(c.layers))
        self.norm = RMSNorm(c.width, c.eps)

    def forward(self, ids: Tensor) -> list[Tensor]:
        """(1, tokens) -> the embedding, every layer output, the last one normalised: ``layers + 1`` tensors."""
        c = self.config
        if ids.shape[1] > MAX_TOKENS:
            raise ValueError(f"Prompts are limited to {MAX_TOKENS} tokens.")
        weight = self.embed_tokens.weight
        x = self.embed_tokens(ids) * torch.tensor(c.width**0.5, dtype=weight.dtype, device=weight.device)
        local = _rotary(ids.shape[1], c.head_dim, c.local_theta, 1.0, ids.device)
        full = _rotary(ids.shape[1], c.full_head_dim, c.full_theta, c.full_rotated, ids.device)
        states = [x]
        for layer in self.layers:
            check()
            cos, sin = full if layer.full else local
            x = layer(x, cos.to(x.dtype), sin.to(x.dtype))
            states.append(x)
        states[-1] = self.norm(x)
        return states
