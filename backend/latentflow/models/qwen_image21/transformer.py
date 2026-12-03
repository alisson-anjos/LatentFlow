"""The Qwen-Image 2.1 diffusion transformer.

One token stream holds the prompt and the pictures: every picture slot of the prompt (a merged vision token)
expands into the four latent tokens it covers, and the picture being generated is appended last. Attention is
causal over the prompt, free inside each conditioning picture, and the generated picture sees everything.
Conditioning tokens are modulated as if at timestep zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

#: latent tokens covered by one merged vision token
TOKENS_PER_SLOT = 4


@dataclass(frozen=True)
class QwenImage21Config:
    channels: int = 64
    layers: int = 32
    heads: int = 32
    head_dim: int = 128
    context_dim: int = 4096
    mlp_ratio: int = 3
    axes: tuple[int, int, int] = (16, 56, 56)
    theta: float = 10_000.0
    eps: float = 1e-6

    @property
    def width(self) -> int:
        return self.heads * self.head_dim


@dataclass(frozen=True)
class Layout:
    """Where everything sits in the token stream of one sample."""

    picture: Tensor  # (length,) bool: latent token positions
    block: Tensor  # (length,) index of the picture a token belongs to, -1 for text
    target: Tensor  # (length,) bool: the picture being generated
    rotary: Tensor  # (length, head_dim / 2) complex rotations

    @property
    def prefix(self) -> int:
        return int((~self.target).sum())


def rotations(shapes: list[tuple[int, int]], picture: Tensor, config: QwenImage21Config) -> Tensor:
    """Time, row and column positions. Text counts upwards; a picture keeps one time position, is centred on
    zero in rows and columns, and advances the counter by its longer side."""
    flags = picture.tolist()
    time: list[int] = []
    rows: list[int] = []
    cols: list[int] = []
    cursor = position = 0

    def text(count: int) -> None:
        nonlocal position
        for value in range(position, position + count):
            time.append(value), rows.append(value), cols.append(value)
        position += count

    for height, width in shapes:
        start = flags.index(True, cursor)
        text(start - cursor)
        cursor = start + height * width
        for y in range(-(height - height // 2), height // 2):
            for x in range(-(width - width // 2), width // 2):
                time.append(position), rows.append(y), cols.append(x)
        position += max(height, width)
    text(len(flags) - cursor)
    parts = []
    for axis, dim in zip((time, rows, cols), config.axes):
        index = torch.tensor(axis, dtype=torch.float32, device=picture.device)
        inverse = 1.0 / config.theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=picture.device) / dim)
        angles = torch.outer(index, inverse)
        parts.append(torch.polar(torch.ones_like(angles), angles))
    return torch.cat(parts, dim=-1)


def layout_for(prompt_slots: Tensor, shapes: list[tuple[int, int]], config: QwenImage21Config) -> Layout:
    """``prompt_slots`` marks the vision tokens of the prompt; ``shapes`` are the latent (rows, cols) of the
    conditioning pictures in prompt order, followed by the picture being generated."""
    target_height, target_width = shapes[-1]
    slots = torch.cat((prompt_slots.bool(), prompt_slots.new_ones(target_height * target_width // TOKENS_PER_SLOT).bool()))
    picture = slots.repeat_interleave(torch.where(slots, TOKENS_PER_SLOT, 1))
    lengths = [h * w for h, w in shapes]
    places = picture.nonzero(as_tuple=True)[0]
    if sum(lengths) != places.numel():
        raise ValueError(f"The pictures need {sum(lengths)} tokens but the prompt reserves {places.numel()}.")
    block = torch.full_like(picture, -1, dtype=torch.long)
    block[places] = torch.repeat_interleave(torch.arange(len(lengths), device=picture.device),
                                            torch.tensor(lengths, device=picture.device))
    target = torch.zeros_like(picture)
    target[places[-lengths[-1]:]] = True
    return Layout(picture, block, target, rotations(shapes, picture, config))


def _rotate(x: Tensor, rotary: Tensor) -> Tensor:
    """x is (batch, length, heads, head_dim); neighbouring channels form one complex number."""
    pairs = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * rotary[None, :, None]).flatten(-2).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class ZeroCenteredRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps) * (self.weight.float() + 1)).to(x.dtype)


class TextProjection(nn.Module):
    def __init__(self, c: QwenImage21Config) -> None:
        super().__init__()
        self.text_norm = ZeroCenteredRMSNorm(c.context_dim, c.eps)
        self.in_layer = nn.Linear(c.context_dim, c.width, bias=False)
        self.out_layer = nn.Linear(c.width, c.width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(F.gelu(self.in_layer(self.text_norm(x)), approximate="tanh"))


class _TimeMLP(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(256, width, bias=False)
        self.linear_2 = nn.Linear(width, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class TimeEmbedding(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.timestep_embedder = _TimeMLP(width)

    def forward(self, t: Tensor, dtype: torch.dtype) -> Tensor:
        frequencies = torch.exp(-math.log(10_000) * torch.arange(128, dtype=torch.float32, device=t.device) / 128)
        angles = 1000.0 * t.float()[:, None] * frequencies[None]
        return self.timestep_embedder(torch.cat((angles.cos(), angles.sin()), dim=-1).to(dtype))


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(width, hidden, bias=False)
        self.out = nn.Linear(hidden, width, bias=False)
        self.gate_layer = nn.Linear(width, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.out(F.silu(self.gate_layer(x)) * self.proj(x))


def _per_token(params: Tensor, target: Tensor) -> Tensor:
    """``params`` has one row per sample plus a final row for timestep zero, used outside the target."""
    return torch.where(target[None, :, None], params[:-1, None], params[-1:, None])


class Attention(nn.Module):
    def __init__(self, c: QwenImage21Config) -> None:
        super().__init__()
        self.heads = c.heads
        self.to_q = nn.Linear(c.width, c.width, bias=False)
        self.to_k = nn.Linear(c.width, c.width, bias=False)
        self.to_v = nn.Linear(c.width, c.width, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(c.width, c.width, bias=False), nn.Identity()])
        self.norm_q, self.norm_k = RMSNorm(c.head_dim, c.eps), RMSNorm(c.head_dim, c.eps)

    def forward(self, x: Tensor, rotary: Tensor, prefix_mask: Tensor) -> Tensor:
        batch, length, _ = x.shape
        q, k, v = (p(x).reshape(batch, length, self.heads, -1) for p in (self.to_q, self.to_k, self.to_v))
        q = _rotate(self.norm_q(q), rotary).transpose(1, 2)
        k = _rotate(self.norm_k(k), rotary).transpose(1, 2).to(v.dtype)
        v, q = v.transpose(1, 2), q.to(v.dtype)
        prefix = prefix_mask.shape[0]
        parts = []
        if prefix:
            parts.append(F.scaled_dot_product_attention(q[:, :, :prefix], k[:, :, :prefix], v[:, :, :prefix], attn_mask=prefix_mask))
        parts.append(F.scaled_dot_product_attention(q[:, :, prefix:], k, v))
        out = torch.cat(parts, dim=2).transpose(1, 2).reshape(batch, length, -1)
        return self.to_out[0](out)


class Block(nn.Module):
    def __init__(self, c: QwenImage21Config) -> None:
        super().__init__()
        self.img_norm1 = nn.LayerNorm(c.width, elementwise_affine=False, eps=c.eps)
        self.attn = Attention(c)
        self.img_norm2 = nn.LayerNorm(c.width, elementwise_affine=False, eps=c.eps)
        self.img_mlp = SwiGLU(c.width, c.width * c.mlp_ratio)

    def forward(self, x: Tensor, modulation: Tensor, rotary: Tensor, prefix_mask: Tensor, target: Tensor) -> Tensor:
        scale1, gate1, scale2, gate2 = (_per_token(p, target) for p in modulation.chunk(4, dim=-1))
        x = x + torch.tanh(gate1) * self.attn(self.img_norm1(x) * (1 + scale1), rotary, prefix_mask)
        return x + torch.tanh(gate2) * self.img_mlp(self.img_norm2(x) * (1 + scale2))


class FinalNorm(nn.Module):
    def __init__(self, c: QwenImage21Config) -> None:
        super().__init__()
        self.linear = nn.Linear(c.width, c.width, bias=False)
        self.norm = nn.LayerNorm(c.width, elementwise_affine=False, eps=c.eps)

    def forward(self, x: Tensor, time: Tensor, target: Tensor) -> Tensor:
        return self.norm(x) * (1 + _per_token(self.linear(F.silu(time)).to(x.dtype), target))


class _Positions(nn.Module):  # the checkpoint has no tensors for positions
    pass


class QwenImage21Transformer(nn.Module):
    def __init__(self, config: QwenImage21Config = QwenImage21Config()) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.gradient_checkpoint_blocks: int | None = None
        self.block_runner = None  # set to wrap every block call (block swapping)
        self.time_text_embed = TimeEmbedding(config.width)
        self.txt_in = TextProjection(config)
        self.img_in = nn.Linear(config.channels, config.width, bias=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.width, 4 * config.width, bias=False))
        self.transformer_blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm_out = FinalNorm(config)
        self.proj_out = nn.Linear(config.width, config.channels, bias=False)

    def forward(self, latents: Tensor, sigma: Tensor, text: Tensor, prompt_slots: Tensor,
                references: list[Tensor] | None = None) -> Tensor:
        """``latents`` (B, C, H, W) being denoised at ``sigma``; ``text`` (B, L, D) prompt states;
        ``references`` conditioning latents in the order their slots appear in the prompt."""
        references = references or []
        batch = latents.shape[0]
        shapes = [(r.shape[2], r.shape[3]) for r in references] + [(latents.shape[2], latents.shape[3])]
        layout = layout_for(prompt_slots, shapes, self.config)
        pictures = torch.cat([p.flatten(2).transpose(1, 2) for p in [*references, latents]], dim=1)
        words = self.txt_in(text)
        reserve = words.new_zeros(batch, shapes[-1][0] * shapes[-1][1] // TOKENS_PER_SLOT, words.shape[2])
        slots = torch.cat((prompt_slots.bool(), prompt_slots.new_ones(reserve.shape[1]).bool()))
        x = torch.cat((words, reserve), dim=1).repeat_interleave(torch.where(slots, TOKENS_PER_SLOT, 1), dim=1)
        x[:, layout.picture] = self.img_in(pictures).to(x.dtype)

        times = torch.cat((sigma.float(), sigma.new_zeros(1).float()))
        time = self.time_text_embed(times, x.dtype)
        modulation = self.modulation(time)
        block = layout.block[: layout.prefix]
        order = torch.arange(layout.prefix, device=x.device)
        prefix_mask = (order[None, :] <= order[:, None]) | ((block[None, :] == block[:, None]) & (block[:, None] >= 0))

        limit = self.gradient_checkpoint_blocks
        for idx, layer in enumerate(self.transformer_blocks):
            call = layer if self.block_runner is None else (lambda *a, layer=layer: self.block_runner(layer, *a))
            args = (x, modulation, layout.rotary, prefix_mask, layout.target)
            if self.gradient_checkpointing and torch.is_grad_enabled() and (limit is None or idx < limit):
                x = checkpoint(call, *args, use_reentrant=False)
            else:
                x = call(*args)
        out = self.proj_out(self.norm_out(x, time, layout.target))
        return out[:, layout.target].transpose(1, 2).reshape(batch, -1, *shapes[-1])
