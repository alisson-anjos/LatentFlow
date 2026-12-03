"""DINOv2 ViT (inference and input gradients). Tensor names follow the released ``model.safetensors``."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.models.vision.layers import LayerScale, attend, split_heads


@dataclass(frozen=True)
class DinoV2Config:
    hidden: int
    heads: int
    depth: int
    patch: int = 14
    positions: int = 1370  # 37 x 37 patches and the class token
    eps: float = 1e-6


VIT_L14 = DinoV2Config(hidden=1024, heads=16, depth=24)


class _Projections(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.query, self.key, self.value = (nn.Linear(hidden, hidden) for _ in range(3))


class _Dense(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden, hidden)


class Attention(nn.Module):
    def __init__(self, c: DinoV2Config) -> None:
        super().__init__()
        self.heads = c.heads
        self.attention = _Projections(c.hidden)
        self.output = _Dense(c.hidden)

    def forward(self, x: Tensor) -> Tensor:
        p = self.attention
        q, k, v = (split_heads(f(x), self.heads) for f in (p.query, p.key, p.value))
        return self.output.dense(attend(q, k, v))


class MLP(nn.Module):
    def __init__(self, c: DinoV2Config) -> None:
        super().__init__()
        self.fc1 = nn.Linear(c.hidden, c.hidden * 4)
        self.fc2 = nn.Linear(c.hidden * 4, c.hidden)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, c: DinoV2Config) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(c.hidden, eps=c.eps)
        self.attention = Attention(c)
        self.layer_scale1 = LayerScale(c.hidden)
        self.norm2 = nn.LayerNorm(c.hidden, eps=c.eps)
        self.mlp = MLP(c)
        self.layer_scale2 = LayerScale(c.hidden)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.layer_scale1(self.attention(self.norm1(x)))
        return x + self.layer_scale2(self.mlp(self.norm2(x)))


class _Patches(nn.Module):
    def __init__(self, c: DinoV2Config) -> None:
        super().__init__()
        self.projection = nn.Conv2d(3, c.hidden, c.patch, stride=c.patch)


class Embeddings(nn.Module):
    def __init__(self, c: DinoV2Config) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, c.hidden))
        self.mask_token = nn.Parameter(torch.zeros(1, c.hidden))
        self.position_embeddings = nn.Parameter(torch.zeros(1, c.positions, c.hidden))
        self.patch_embeddings = _Patches(c)

    def positions(self, rows: int, cols: int) -> Tensor:
        """The learned square grid, resampled to the image's grid."""
        table = self.position_embeddings
        side = int((table.shape[1] - 1) ** 0.5)
        if (rows, cols) == (side, side):
            return table
        grid = table[:, 1:].reshape(1, side, side, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid.float(), size=(rows, cols), mode="bicubic", align_corners=False)
        return torch.cat((table[:, :1], grid.flatten(2).transpose(1, 2).to(table.dtype)), dim=1)

    def forward(self, pixels: Tensor) -> Tensor:
        grid = self.patch_embeddings.projection(pixels)
        rows, cols = grid.shape[-2:]
        tokens = torch.cat((self.cls_token.expand(pixels.shape[0], -1, -1), grid.flatten(2).transpose(1, 2)), dim=1)
        return tokens + self.positions(rows, cols)


class _Encoder(nn.Module):
    def __init__(self, c: DinoV2Config) -> None:
        super().__init__()
        self.layer = nn.ModuleList(Block(c) for _ in range(c.depth))


class DinoV2(nn.Module):
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def __init__(self, config: DinoV2Config) -> None:
        super().__init__()
        self.config = config
        self.patch_size = config.patch
        self.embeddings = Embeddings(config)
        self.encoder = _Encoder(config)
        self.layernorm = nn.LayerNorm(config.hidden, eps=config.eps)

    def forward(self, pixels: Tensor, layers: list[int]) -> list[tuple[Tensor, Tensor]]:
        x = self.embeddings(pixels)
        out = []
        for index, block in enumerate(self.encoder.layer):
            x = block(x)
            if index in layers:
                y = self.layernorm(x)
                out.append((y[:, :1], y[:, 1:]))
        return out
