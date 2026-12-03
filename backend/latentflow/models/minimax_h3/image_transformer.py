"""MiniMax-H3-Image transformer, AdaLN-pruned layout with the six step heads fused into the output layer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from latentflow.models.common.layers import RMSNorm
from latentflow.models.minimax_h3.layers import (
    EPS, MODALITIES, Block, CurveModulation, TokenRefiner, curve_coordinates, modulate, rotary)


@dataclass(frozen=True)
class ImageConfig:
    layers: int = 50
    refiner_layers: int = 2
    width: int = 5376
    heads: int = 56
    head_dim: int = 128
    hidden: int = 14336
    channels: int = 24
    patch: int = 2
    text_dim: int = 5120
    time_coordinates: int = 8
    time_grid: int = 1025
    steps: int = 6


class FinalLayer(nn.Module):
    def __init__(self, c: ImageConfig) -> None:
        super().__init__()
        self.norm = RMSNorm(c.width, EPS)
        self.adaln_proj = CurveModulation(c.width, c.time_coordinates, 2, 1)
        self.video_out = nn.Linear(c.width, c.channels * c.patch**2 * c.steps)


class ImageTransformer(nn.Module):
    def __init__(self, c: ImageConfig = ImageConfig()) -> None:
        super().__init__()
        self.config = c
        self.gradient_checkpointing = False
        self.gradient_checkpoint_blocks: int | None = None
        self.block_runner = None  # set to wrap every block call (block swapping)
        self.video_patch_proj = nn.Linear(c.channels * c.patch**2, c.width)
        self.condition_proj = nn.Linear(c.text_dim, c.width)
        self.token_refiner = TokenRefiner(c.refiner_layers, c.width, c.heads, c.head_dim, c.hidden)
        self.blocks = nn.ModuleList(
            Block(c.width, c.heads, c.head_dim, c.hidden, CurveModulation(c.width, c.time_coordinates, 6, MODALITIES))
            for _ in range(c.layers))
        self.final_layer = FinalLayer(c)
        self.adaln_t_table = nn.Parameter(torch.empty(c.time_grid, c.time_coordinates), requires_grad=False)

    def forward(self, pictures: Tensor, text: Tensor, positions: Tensor, times: Tensor, time_index: Tensor,
                tags: Tensor, head: int) -> Tensor:
        """The sequence is the text rows followed by the picture rows (references first).

        ``pictures``: (picture rows, 96); ``text``: (text rows, 5120); ``positions``: (rows, 3);
        ``times``: the distinct time values; ``time_index``: which of them each row uses; ``tags``: modality of
        each row (0 picture, 1 text); ``head``: which of the six step heads reads out. Returns the velocity
        towards the data for every picture row."""
        c = self.config
        dtype = self.condition_proj.bias.dtype
        picture = self.video_patch_proj(pictures.to(self.video_patch_proj.bias.dtype))
        words = self.token_refiner(self.condition_proj(text.to(dtype)))
        x = torch.cat((words, picture.to(words.dtype)), dim=0)
        time = curve_coordinates(self.adaln_t_table, times)
        rows = time_index * MODALITIES + tags
        cos, sin = rotary(positions)
        limit = self.gradient_checkpoint_blocks
        for idx, block in enumerate(self.blocks):
            call = block if self.block_runner is None else (lambda *a, block=block: self.block_runner(block, *a))
            if self.gradient_checkpointing and torch.is_grad_enabled() and (limit is None or idx < limit):
                x = checkpoint(call, x, time, rows, cos, sin, use_reentrant=False)
            else:
                x = call(x, time, rows, cos, sin)
        final = self.final_layer
        shift, scale = final.adaln_proj(time)
        x = modulate(final.norm(x), shift, scale, time_index)[text.shape[0] :]
        out = final.video_out(x.to(final.video_out.bias.dtype)).view(x.shape[0], c.steps, -1)
        return out[:, 0] if head == 0 else out[:, 0] + out[:, head]
