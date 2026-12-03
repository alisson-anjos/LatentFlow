"""The vision tower: a ViT with 2D rotary positions, a patch merger and "deepstack" side outputs."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.models.common.layers import rotate
from latentflow.models.qwen3_vl.config import VisionConfig


def merge_order(rows: int, cols: int, merge: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Row and column of every patch in the order ``preprocess.patchify`` emits them."""
    r, c = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij")
    shape = (rows // merge, merge, cols // merge, merge)
    return tuple(x.reshape(shape).transpose(1, 2).flatten() for x in (r, c))


class PatchEmbed(nn.Module):
    def __init__(self, c: VisionConfig) -> None:
        super().__init__()
        kernel = (c.temporal_patch_size, c.patch_size, c.patch_size)
        self.kernel = (3, *kernel)
        self.proj = nn.Conv3d(3, c.hidden_size, kernel, stride=kernel)

    def forward(self, patches: Tensor) -> Tensor:
        return self.proj(patches.reshape(-1, *self.kernel).to(self.proj.weight.dtype)).flatten(1)


class Attention(nn.Module):
    def __init__(self, c: VisionConfig) -> None:
        super().__init__()
        self.heads = c.num_heads
        self.qkv = nn.Linear(c.hidden_size, c.hidden_size * 3)
        self.proj = nn.Linear(c.hidden_size, c.hidden_size)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        length, dim = x.shape
        q, k, v = self.qkv(x).reshape(length, 3, self.heads, -1).permute(1, 2, 0, 3).unbind(0)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        out = F.scaled_dot_product_attention(q[None], k[None], v[None])[0]
        return self.proj(out.transpose(0, 1).reshape(length, dim))


class MLP(nn.Module):
    def __init__(self, c: VisionConfig) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(c.hidden_size, c.intermediate_size)
        self.linear_fc2 = nn.Linear(c.intermediate_size, c.hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, c: VisionConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(c.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(c.hidden_size, eps=1e-6)
        self.attn = Attention(c)
        self.mlp = MLP(c)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class Merger(nn.Module):
    """Joins each 2x2 group of patches into one language model token."""

    def __init__(self, c: VisionConfig, normalise_joined: bool) -> None:
        super().__init__()
        self.joined = c.hidden_size * c.merge_size**2
        self.normalise_joined = normalise_joined
        self.norm = nn.LayerNorm(self.joined if normalise_joined else c.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.joined, self.joined)
        self.linear_fc2 = nn.Linear(self.joined, c.out_hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x.reshape(-1, self.joined)) if self.normalise_joined else self.norm(x).reshape(-1, self.joined)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class VisionTower(nn.Module):
    def __init__(self, c: VisionConfig) -> None:
        super().__init__()
        self.config = c
        self.patch_embed = PatchEmbed(c)
        self.pos_embed = nn.Embedding(c.positions, c.hidden_size)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.depth))
        self.merger = Merger(c, False)
        self.deepstack_merger_list = nn.ModuleList(Merger(c, True) for _ in c.deepstack)

    def positions(self, rows: int, cols: int, device: torch.device) -> Tensor:
        """The learned square position grid resampled to this image."""
        side = int(self.config.positions**0.5)
        table = self.pos_embed.weight.reshape(side, side, -1).permute(2, 0, 1)[None].float()
        grid = F.interpolate(table, size=(rows, cols), mode="bilinear", align_corners=True)[0]
        r, c = merge_order(rows, cols, self.config.merge_size, device)
        return grid[:, r, c].t()

    def rotary(self, rows: int, cols: int, device: torch.device) -> tuple[Tensor, Tensor]:
        half = self.config.hidden_size // self.config.num_heads // 2
        inverse = 1.0 / self.config.rope_theta ** (torch.arange(0, half, 2, dtype=torch.float32, device=device) / half)
        r, c = merge_order(rows, cols, self.config.merge_size, device)
        angles = torch.cat((r[:, None].float() * inverse, c[:, None].float() * inverse), dim=-1)
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos(), angles.sin()

    def forward(self, patches: Tensor, grid: tuple[int, int]) -> tuple[Tensor, list[Tensor]]:
        """One picture -> (tokens, deepstack tokens for the first language model layers)."""
        rows, cols = grid
        x = self.patch_embed(patches)
        x = x + self.positions(rows, cols, x.device).to(x.dtype)
        cos, sin = self.rotary(rows, cols, x.device)  # kept in float32
        side = []
        for index, block in enumerate(self.blocks):
            x = block(x, cos, sin)
            if index in self.config.deepstack:
                side.append(self.deepstack_merger_list[self.config.deepstack.index(index)](x))
        return self.merger(x), side
