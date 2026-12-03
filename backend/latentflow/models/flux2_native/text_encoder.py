"""Qwen3 text encoder (inference only), as FLUX.2 Klein uses it: hidden states of layers 9, 18 and 27."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.models.common.layers import GatedMLP, RMSNorm, rotate as _rotate

OUTPUT_LAYERS = (9, 18, 27)


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int = 151936
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_layers: int = 36
    num_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    rope_theta: float = 1_000_000.0
    rms_eps: float = 1e-6


class Attention(nn.Module):
    def __init__(self, c: Qwen3Config) -> None:
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.num_heads * c.head_dim, c.hidden_size, bias=False)
        self.q_norm, self.k_norm = RMSNorm(c.head_dim, c.rms_eps), RMSNorm(c.head_dim, c.rms_eps)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, mask: Tensor) -> Tensor:
        batch, length, _ = x.shape
        c = self.c

        def heads(t: Tensor, count: int) -> Tensor:
            return t.reshape(batch, length, count, c.head_dim)

        q = self.q_norm(heads(self.q_proj(x), c.num_heads)).transpose(1, 2)
        k = self.k_norm(heads(self.k_proj(x), c.num_kv_heads)).transpose(1, 2)
        v = heads(self.v_proj(x), c.num_kv_heads).transpose(1, 2)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        repeat = c.num_heads // c.num_kv_heads
        k, v = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(batch, length, -1))


class DecoderLayer(nn.Module):
    def __init__(self, c: Qwen3Config) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden_size, c.rms_eps)
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.rms_eps)
        self.mlp = GatedMLP(c.hidden_size, c.intermediate_size)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, mask: Tensor) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3TextEncoder(nn.Module):
    """Only the layers up to the last requested hidden state are built."""

    def __init__(self, config: Qwen3Config = Qwen3Config(), output_layers: tuple[int, ...] = OUTPUT_LAYERS) -> None:
        super().__init__()
        self.config, self.output_layers = config, output_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(config) for _ in range(max(output_layers)))

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        c, device = self.config, input_ids.device
        batch, length = input_ids.shape
        frequencies = 1.0 / (c.rope_theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float32, device=device) / c.head_dim))
        angles = torch.arange(length, dtype=torch.float32, device=device)[:, None] * frequencies[None]
        angles = torch.cat((angles, angles), dim=-1)
        hidden = self.embed_tokens(input_ids)
        cos, sin = angles.cos().to(hidden.dtype), angles.sin().to(hidden.dtype)
        causal = torch.ones(length, length, dtype=torch.bool, device=device).tril()
        # Right padding: every row, padding rows included, sees only earlier real tokens. The diffusion
        # transformer reads all positions, so padding tokens must not attend to padding (not even themselves).
        mask = causal[None, None] & attention_mask.bool()[:, None, None, :]
        wanted = {}
        for index, layer in enumerate(self.layers, start=1):
            hidden = layer(hidden, cos, sin, mask)
            if index in self.output_layers:
                wanted[index] = hidden
        stacked = torch.stack([wanted[i] for i in self.output_layers], dim=1)  # (B, n, L, D)
        return stacked.transpose(1, 2).reshape(batch, length, -1)
