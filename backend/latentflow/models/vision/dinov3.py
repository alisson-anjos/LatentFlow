"""DINOv3 ViT (inference and input gradients). Tensor names follow the released ``model.safetensors``."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.models.vision.layers import LayerScale, attend, split_heads


@dataclass(frozen=True)
class DinoV3Config:
    hidden: int
    mlp: int
    heads: int
    depth: int
    patch: int = 16
    registers: int = 4
    rope_theta: float = 100.0
    eps: float = 1e-5


VIT_B16 = DinoV3Config(hidden=768, mlp=3072, heads=12, depth=12)
VIT_L16 = DinoV3Config(hidden=1024, mlp=4096, heads=16, depth=24)


def rope(rows: int, cols: int, head_dim: int, theta: float, device: torch.device) -> tuple[Tensor, Tensor]:
    """Axial rotary angles from patch centres in [-1, 1]; one (cos, sin) row per patch."""
    ys = (torch.arange(0.5, rows, device=device, dtype=torch.float32) / rows) * 2.0 - 1.0
    xs = (torch.arange(0.5, cols, device=device, dtype=torch.float32) / cols) * 2.0 - 1.0
    coords = torch.stack(torch.meshgrid(ys, xs, indexing="ij"), dim=-1).flatten(0, 1)
    inverse = 1.0 / theta ** torch.arange(0, 1, 4 / head_dim, dtype=torch.float32, device=device)
    angles = (2.0 * math.pi * coords[:, :, None] * inverse[None, None, :]).flatten(1, 2).tile(2)
    return angles.cos(), angles.sin()


def _rotate_patches(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate patch tokens only; class and register tokens in front stay untouched."""
    prefix = x.shape[-2] - cos.shape[0]
    head, patches = x[..., :prefix, :], x[..., prefix:, :]
    first, second = patches.chunk(2, dim=-1)
    patches = patches * cos.to(x.dtype) + torch.cat((-second, first), dim=-1) * sin.to(x.dtype)
    return torch.cat((head, patches), dim=-2)


class Attention(nn.Module):
    def __init__(self, c: DinoV3Config) -> None:
        super().__init__()
        self.heads = c.heads
        self.q_proj = nn.Linear(c.hidden, c.hidden)
        self.k_proj = nn.Linear(c.hidden, c.hidden, bias=False)
        self.v_proj = nn.Linear(c.hidden, c.hidden)
        self.o_proj = nn.Linear(c.hidden, c.hidden)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        q, k, v = (split_heads(p(x), self.heads) for p in (self.q_proj, self.k_proj, self.v_proj))
        return self.o_proj(attend(_rotate_patches(q, cos, sin), _rotate_patches(k, cos, sin), v))


class MLP(nn.Module):
    def __init__(self, c: DinoV3Config) -> None:
        super().__init__()
        self.up_proj = nn.Linear(c.hidden, c.mlp)
        self.down_proj = nn.Linear(c.mlp, c.hidden)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.gelu(self.up_proj(x)))


class Block(nn.Module):
    def __init__(self, c: DinoV3Config) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(c.hidden, eps=c.eps)
        self.attention = Attention(c)
        self.layer_scale1 = LayerScale(c.hidden)
        self.norm2 = nn.LayerNorm(c.hidden, eps=c.eps)
        self.mlp = MLP(c)
        self.layer_scale2 = LayerScale(c.hidden)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.layer_scale1(self.attention(self.norm1(x), cos, sin))
        return x + self.layer_scale2(self.mlp(self.norm2(x)))


class Embeddings(nn.Module):
    def __init__(self, c: DinoV3Config) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, c.hidden))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, c.hidden))
        self.register_tokens = nn.Parameter(torch.zeros(1, c.registers, c.hidden))
        self.patch_embeddings = nn.Conv2d(3, c.hidden, c.patch, stride=c.patch)

    def forward(self, pixels: Tensor) -> tuple[Tensor, int, int]:
        grid = self.patch_embeddings(pixels)
        rows, cols = grid.shape[-2:]
        batch = pixels.shape[0]
        tokens = torch.cat((self.cls_token.expand(batch, -1, -1), self.register_tokens.expand(batch, -1, -1),
                            grid.flatten(2).transpose(1, 2)), dim=1)
        return tokens, rows, cols


class DinoV3(nn.Module):
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def __init__(self, config: DinoV3Config) -> None:
        super().__init__()
        self.config = config
        self.patch_size = config.patch
        self.embeddings = Embeddings(config)
        self.layer = nn.ModuleList(Block(config) for _ in range(config.depth))
        self.norm = nn.LayerNorm(config.hidden, eps=config.eps)

    def forward(self, pixels: Tensor, layers: list[int]) -> list[tuple[Tensor, Tensor]]:
        """(class token, patch tokens), both normalised, after each requested block."""
        x, rows, cols = self.embeddings(pixels)
        cos, sin = rope(rows, cols, self.config.hidden // self.config.heads, self.config.rope_theta, pixels.device)
        out = []
        for index, block in enumerate(self.layer):
            x = block(x, cos, sin)
            if index in layers:
                y = self.norm(x)
                out.append((y[:, :1], y[:, 1 + self.config.registers:]))
        return out
