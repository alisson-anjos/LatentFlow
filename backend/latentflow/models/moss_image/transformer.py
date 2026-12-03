"""The MOSS-Image diffusion transformer: refined text tokens and latent tokens in one stream, with one shared
timestep modulation for all blocks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from latentflow.models.common.layers import RMSNorm


@dataclass(frozen=True)
class MossConfig:
    width: int = 3072
    ffn: int = 8192
    heads: int = 24
    layers: int = 42
    text_dim: int = 4096
    frequencies: int = 256
    channels: int = 128
    rope_base: float = 10_000.0


def situ(hidden: Tensor, gate: Tensor) -> Tensor:
    """The model's gated activation, soft clipped on both sides."""
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def rope(config: MossConfig, rows: int, cols: int, words: int, device: torch.device) -> Tensor:
    """Four axes per token: unused, sequence, row, column. Picture tokens come first and are centred."""
    bands_count = config.width // config.heads // 8
    bands = 1.0 / config.rope_base ** (torch.arange(bands_count, dtype=torch.float32, device=device) / bands_count)
    h, w = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij")
    picture = torch.stack((torch.zeros_like(h), torch.full_like(h, words), h, w), -1).flatten(0, 1).float()
    picture[:, 2] -= (rows - 1) / 2
    picture[:, 3] -= (cols - 1) / 2
    text = torch.zeros(words, 4, device=device)
    text[:, 1] = torch.arange(words, device=device)
    phase = torch.cat((picture, text)).unsqueeze(-1) * bands
    return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2)[None]


def attend(q: Tensor, k: Tensor, v: Tensor, positions: Tensor, heads: int) -> Tensor:
    """``q``/``k`` already normalised, flat per head; ``positions`` holds all sines then all cosines."""
    sine, cosine = (torch.cat((x, x), -1).unsqueeze(-2) for x in positions.chunk(2, -1))

    def turn(x: Tensor) -> Tensor:
        x = x.reshape(*x.shape[:2], heads, -1)
        first, second = x.chunk(2, -1)
        return (x * cosine + torch.cat((-second, first), -1) * sine).to(v.dtype).transpose(1, 2)

    values = v.reshape(*v.shape[:2], heads, -1).transpose(1, 2)
    return F.scaled_dot_product_attention(turn(q), turn(k), values).transpose(1, 2).flatten(2)


def _per_head(norm: nn.Module, x: Tensor, heads: int) -> Tensor:
    return norm(x.unflatten(-1, (heads, -1))).flatten(2)


class TextBlock(nn.Module):
    def __init__(self, c: MossConfig) -> None:
        super().__init__()
        self.heads = c.heads
        self.norm1, self.norm2 = RMSNorm(c.width, 1e-6), RMSNorm(c.width, 1e-6)
        self.q_norm, self.k_norm = RMSNorm(c.width // c.heads, 1e-6), RMSNorm(c.width // c.heads, 1e-6)
        self.qkv = nn.Linear(c.width, 3 * c.width)
        self.proj = nn.Linear(c.width, c.width)
        self.ffn_gate, self.ffn_up = nn.Linear(c.width, c.ffn), nn.Linear(c.width, c.ffn)
        self.ffn_down = nn.Linear(c.ffn, c.width)

    def forward(self, x: Tensor, positions: Tensor) -> Tensor:
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        x = x + self.proj(attend(_per_head(self.q_norm, q, self.heads), _per_head(self.k_norm, k, self.heads), v, positions, self.heads))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class TextProjection(nn.Module):
    def __init__(self, c: MossConfig) -> None:
        super().__init__()
        self.proj = nn.Linear(c.text_dim, c.width)
        self.blocks = nn.ModuleList(TextBlock(c) for _ in range(2))

    def forward(self, x: Tensor, positions: Tensor) -> Tensor:
        x = self.proj(x)
        for block in self.blocks:
            x = block(x, positions)
        return x


class Block(nn.Module):
    def __init__(self, c: MossConfig) -> None:
        super().__init__()
        self.heads = c.heads
        self.norm1, self.norm2 = RMSNorm(c.width, 1e-6), RMSNorm(c.width, 1e-6)
        self.q_norm, self.k_norm = RMSNorm(c.width // c.heads, 1e-6), RMSNorm(c.width // c.heads, 1e-6)
        self.proj = nn.ModuleDict({name: nn.Linear(c.width, c.width, bias=False) for name in ("q", "k", "v", "o")})
        self.proj["ffn_up_gate"] = nn.Linear(c.width, 2 * c.ffn, bias=False)
        self.proj["ffn_down"] = nn.Linear(c.ffn, c.width, bias=False)

    def forward(self, x: Tensor, positions: Tensor, modulation: Tensor) -> Tensor:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = (self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]).to(x.dtype)
        q = _per_head(self.q_norm, self.proj["q"](y), self.heads)
        k = _per_head(self.k_norm, self.proj["k"](y), self.heads)
        x = x + self.proj["o"](attend(q, k, self.proj["v"](y), positions, self.heads)) * gate_a[:, None]
        y = (self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]).to(x.dtype)
        hidden, gate = self.proj["ffn_up_gate"](y).chunk(2, -1)
        return x + self.proj["ffn_down"](situ(hidden, gate)) * gate_f[:, None]


class MossTransformer(nn.Module):
    def __init__(self, c: MossConfig = MossConfig()) -> None:
        super().__init__()
        self.config = c
        self.gradient_checkpointing = False
        self.gradient_checkpoint_blocks: int | None = None
        self.block_runner = None  # set to wrap every block call (block swapping)
        self.video_embedder = nn.Linear(c.channels, c.width)
        self.text_embedder = TextProjection(c)
        self.time_embedding = nn.Sequential(nn.Linear(c.frequencies, c.width), nn.SiLU(), nn.Linear(c.width, c.width))
        self.shared_block_modulation = nn.Linear(c.width, 6 * c.width)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.final_norm_video = RMSNorm(c.width, 1e-6)
        self.final_linear_video = nn.Linear(c.width, c.channels, bias=False)
        self.video_head_modulation = nn.Linear(c.width, 2 * c.width)

    def forward(self, latents: Tensor, timestep: Tensor, text: Tensor) -> Tensor:
        """``latents`` (1, C, H, W), ``timestep`` in 0..1000, ``text`` (1, L, D) without padding."""
        c, dtype = self.config, latents.dtype
        batch, _, rows, cols = latents.shape
        half = c.frequencies // 2
        frequencies = 10000 ** (-torch.arange(half, device=latents.device, dtype=torch.float64) / half)
        phase = timestep.reshape(-1).expand(batch).double()[:, None] * frequencies
        time = self.time_embedding(torch.cat((phase.cos(), phase.sin()), -1).float().to(dtype))
        modulation = self.shared_block_modulation(time).view(batch, 6, -1)
        head = self.video_head_modulation(time).view(batch, 2, -1)
        picture = self.video_embedder(latents.flatten(2).transpose(1, 2).contiguous())
        positions = rope(c, rows, cols, text.shape[1], latents.device)
        words = self.text_embedder(text.to(dtype), positions[:, rows * cols :])
        x = torch.cat((picture, words.expand(batch, -1, -1)), 1)
        limit = self.gradient_checkpoint_blocks
        for idx, layer in enumerate(self.layers):
            call = layer if self.block_runner is None else (lambda *a, layer=layer: self.block_runner(layer, *a))
            if self.gradient_checkpointing and torch.is_grad_enabled() and (limit is None or idx < limit):
                x = checkpoint(call, x, positions, modulation, use_reentrant=False)
            else:
                x = call(x, positions, modulation)
        x = self.final_norm_video(x[:, : rows * cols])
        x = self.final_linear_video(x * (1 + head[:, 1, None]) + head[:, 0, None])
        return x.transpose(1, 2).reshape(batch, -1, rows, cols)
