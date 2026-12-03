"""Qwen3.5 text model as MOSS-Image uses it: three "linear attention" (Gated DeltaNet) layers for every
full attention layer; the output is the final normalised hidden state."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.models.common.layers import GatedMLP, rotate


@dataclass(frozen=True)
class Qwen35Config:
    vocab_size: int = 248320
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_layers: int = 32
    full_every: int = 4
    # full attention
    num_heads: int = 16
    num_kv_heads: int = 4
    head_dim: int = 256
    rotary_dim: int = 64
    rope_theta: float = 10_000_000.0
    # linear attention
    key_heads: int = 16
    value_heads: int = 32
    key_dim: int = 128
    value_dim: int = 128
    conv_kernel: int = 4
    rms_eps: float = 1e-6


class RMSNorm(nn.Module):
    """Qwen3.5's RMS norm: the stored weight is the offset from one."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps) * (1.0 + self.weight.float())).to(x.dtype)


class FullAttention(nn.Module):
    """Causal attention whose query projection also produces an output gate."""

    def __init__(self, c: Qwen35Config) -> None:
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * c.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.num_heads * c.head_dim, c.hidden_size, bias=False)
        self.q_norm, self.k_norm = RMSNorm(c.head_dim, c.rms_eps), RMSNorm(c.head_dim, c.rms_eps)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        c = self.c
        batch, length, _ = x.shape
        pairs = self.q_proj(x).view(batch, length, -1, c.head_dim * 2)
        q, gate = pairs.chunk(2, dim=-1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(batch, length, c.num_kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, c.num_kv_heads, c.head_dim).transpose(1, 2)
        # only the first part of every head is rotated
        q = torch.cat((rotate(q[..., : c.rotary_dim], cos, sin), q[..., c.rotary_dim :]), dim=-1)
        k = torch.cat((rotate(k[..., : c.rotary_dim], cos, sin), k[..., c.rotary_dim :]), dim=-1)
        repeat = c.num_heads // c.num_kv_heads
        out = F.scaled_dot_product_attention(q, k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1), is_causal=True)
        out = out.transpose(1, 2).reshape(batch, length, -1) * torch.sigmoid(gate.reshape(batch, length, -1))
        return self.o_proj(out)


def delta_rule(q: Tensor, k: Tensor, v: Tensor, decay_log: Tensor, beta: Tensor) -> Tensor:
    """The gated delta rule, token by token. ``q``/``k``: (B, L, heads, key); ``v``: (B, L, value heads, value);
    ``decay_log``/``beta``: (B, L, value heads). A memory per value head decays, is corrected towards the new
    key/value pair, and is then read with the query."""
    repeat = v.shape[2] // k.shape[2]
    unit = lambda t: t * torch.rsqrt(t.pow(2).sum(-1, keepdim=True) + 1e-6)
    q = unit(q.float()).repeat_interleave(repeat, 2) * q.shape[-1] ** -0.5
    k = unit(k.float()).repeat_interleave(repeat, 2)
    v, decay, beta = v.float(), decay_log.float().exp(), beta.float()
    memory = v.new_zeros(v.shape[0], v.shape[2], k.shape[-1], v.shape[-1])
    out = []
    for t in range(v.shape[1]):
        memory = memory * decay[:, t, :, None, None]
        recalled = torch.einsum("bhk,bhkv->bhv", k[:, t], memory)
        update = (v[:, t] - recalled) * beta[:, t, :, None]
        memory = memory + k[:, t, :, :, None] * update[:, :, None, :]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], memory))
    return torch.stack(out, dim=1)


class GatedNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor, gate: Tensor) -> Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * y.to(x.dtype) * F.silu(gate.float())).to(x.dtype)


class LinearAttention(nn.Module):
    def __init__(self, c: Qwen35Config) -> None:
        super().__init__()
        self.c = c
        keys, values = c.key_heads * c.key_dim, c.value_heads * c.value_dim
        mixed = keys * 2 + values
        self.in_proj_qkv = nn.Linear(c.hidden_size, mixed, bias=False)
        self.in_proj_z = nn.Linear(c.hidden_size, values, bias=False)
        self.in_proj_b = nn.Linear(c.hidden_size, c.value_heads, bias=False)
        self.in_proj_a = nn.Linear(c.hidden_size, c.value_heads, bias=False)
        self.conv1d = nn.Conv1d(mixed, mixed, c.conv_kernel, groups=mixed, padding=c.conv_kernel - 1, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(c.value_heads))
        self.A_log = nn.Parameter(torch.zeros(c.value_heads))
        self.norm = GatedNorm(c.value_dim, c.rms_eps)
        self.out_proj = nn.Linear(values, c.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        c = self.c
        batch, length, _ = x.shape
        mixed = self.in_proj_qkv(x).transpose(1, 2)
        mixed = F.silu(self.conv1d(mixed)[..., :length]).transpose(1, 2)  # causal: the padded tail is cut off
        keys = c.key_heads * c.key_dim
        q, k, v = mixed.split((keys, keys, c.value_heads * c.value_dim), dim=-1)
        q, k = (t.reshape(batch, length, c.key_heads, c.key_dim) for t in (q, k))
        v = v.reshape(batch, length, c.value_heads, c.value_dim)
        decay_log = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias.float())
        read = delta_rule(q, k, v, decay_log, torch.sigmoid(self.in_proj_b(x).float())).to(x.dtype)
        gate = self.in_proj_z(x).reshape(batch, length, c.value_heads, c.value_dim)
        return self.out_proj(self.norm(read, gate).reshape(batch, length, -1))


class Layer(nn.Module):
    def __init__(self, c: Qwen35Config, full: bool) -> None:
        super().__init__()
        self.full = full
        if full:
            self.self_attn = FullAttention(c)
        else:
            self.linear_attn = LinearAttention(c)
        self.input_layernorm = RMSNorm(c.hidden_size, c.rms_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.rms_eps)
        self.mlp = GatedMLP(c.hidden_size, c.intermediate_size)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        normed = self.input_layernorm(x)
        x = x + (self.self_attn(normed, cos, sin) if self.full else self.linear_attn(normed))
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen35TextModel(nn.Module):
    def __init__(self, c: Qwen35Config = Qwen35Config()) -> None:
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(Layer(c, (i + 1) % c.full_every == 0) for i in range(c.num_layers))
        self.norm = RMSNorm(c.hidden_size, c.rms_eps)

    def forward(self, ids: Tensor) -> Tensor:
        c = self.config
        x = self.embed_tokens(ids)
        # plain text: the three position axes are equal, so one set of rotary angles serves
        inverse = 1.0 / c.rope_theta ** (torch.arange(0, c.rotary_dim, 2, dtype=torch.float32, device=ids.device) / c.rotary_dim)
        angles = torch.arange(ids.shape[1], dtype=torch.float32, device=ids.device)[:, None] * inverse
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin = angles.cos(), angles.sin()
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.norm(x)
