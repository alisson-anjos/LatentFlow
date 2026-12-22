"""MiniMax-H3 video + audio transformer (FL2VA / Ref2VA checkpoints, AdaLN-pruned layout)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from latentflow.models.common.layers import RMSNorm
from latentflow.models.minimax_h3.layers import (
    EPS, MODALITIES, Block, CurveModulation, TokenRefiner, curve_coordinates, modulate, rotary)
from latentflow.models.minimax_h3.video_sequence import Sequence as Layout

AUDIO_CHANNELS = 32


@dataclass(frozen=True)
class VideoConfig:
    layers: int = 50
    refiner_layers: int = 2
    width: int = 5376
    heads: int = 56
    head_dim: int = 128
    hidden: int = 14336
    patch_dim: int = 96
    text_dim: int = 5120
    time_coordinates: int = 8
    time_grid: int = 1025


class FinalLayer(nn.Module):
    def __init__(self, c: VideoConfig) -> None:
        super().__init__()
        self.norm = RMSNorm(c.width, EPS)
        self.adaln_proj = CurveModulation(c.width, c.time_coordinates, 2, 1)
        self.video_out = nn.Linear(c.width, c.patch_dim)
        self.audio_out = nn.Linear(c.width, AUDIO_CHANNELS)


class VideoTransformer(nn.Module):
    def __init__(self, c: VideoConfig = VideoConfig()) -> None:
        super().__init__()
        self.config = c
        self.gradient_checkpointing = False
        self.gradient_checkpoint_blocks: int | None = None
        self.block_runner = None
        self.video_patch_proj = nn.Linear(c.patch_dim, c.width)
        self.audio_patch_proj = nn.Linear(AUDIO_CHANNELS, c.width)
        self.condition_proj = nn.Linear(c.text_dim, c.width)
        self.token_refiner = TokenRefiner(c.refiner_layers, c.width, c.heads, c.head_dim, c.hidden)
        self.blocks = nn.ModuleList(
            Block(c.width, c.heads, c.head_dim, c.hidden, CurveModulation(c.width, c.time_coordinates, 6, MODALITIES))
            for _ in range(c.layers))
        self.final_layer = FinalLayer(c)
        self.adaln_t_table = nn.Parameter(torch.empty(c.time_grid, c.time_coordinates), requires_grad=False)

    def forward(self, video: Tensor, audio: Tensor, text: Tensor, layout: Layout, times: Tensor,
                time_index: Tensor, local=None, patches=None, middle=None) -> tuple[Tensor, Tensor]:
        """``video``: (visual rows, 96), conditions first; ``audio``: (audio rows, 32), conditions first;
        ``text``: (text rows, 5120); ``times``: distinct time values in [0, 1] (1 is clean) and ``time_index``
        which one each row of the sequence uses. Returns velocities towards the data for all visual and audio rows.

        With ``patches`` (a ``video_patches.Route``), ``video`` holds only the condition rows, the generated video
        comes in the route's coarser tokens, and the first output is the native rows of the generated video.

        With ``middle`` (a ``merged_middle.MiddleRoute``), its range of blocks sees one token per 2 x 2 cell."""
        dtype = self.condition_proj.bias.dtype
        words = self.token_refiner(self.condition_proj(text.to(dtype)))
        pictures = self.video_patch_proj(video.to(self.video_patch_proj.bias.dtype))
        if patches is not None:
            pictures = torch.cat([pictures, patches.embed(self.video_patch_proj).to(pictures.dtype)])
        sounds = self.audio_patch_proj(audio.to(self.audio_patch_proj.bias.dtype))
        x = words.new_zeros(layout.rows, self.config.width)
        x = x.index_copy(0, layout.text_rows, words)
        x = x.index_copy(0, layout.video_rows, pictures.to(words.dtype))
        x = x.index_copy(0, layout.audio_rows, sounds.to(words.dtype))
        time = curve_coordinates(self.adaln_t_table, times)
        rows = time_index * MODALITIES + layout.tags
        cos, sin = rotary(layout.positions)
        limit = self.gradient_checkpoint_blocks
        generated_rows = layout.video_rows[layout.video_conditions:] if middle is not None else None
        opened, outside = None, (rows, cos, sin)
        for idx, block in enumerate(self.blocks):
            if middle is not None and middle.merges and idx == middle.begin:
                opened, x, rows, cos, sin = middle.module.open(x, rows, layout.positions, generated_rows, middle.grid)
            call = block if self.block_runner is None else (lambda *a, block=block: self.block_runner(block, *a))
            args = (x, time, rows, cos, sin)
            if local is not None and hasattr(block, "local_residual"):
                args += (local,)
            if self.gradient_checkpointing and torch.is_grad_enabled() and (limit is None or idx < limit):
                x = checkpoint(call, *args, use_reentrant=False)
            else:
                x = call(*args)
            if middle is not None and idx == middle.stop:
                if opened is not None:
                    x = middle.module.close(opened, x, middle.grid, middle.level)
                    opened, (rows, cos, sin) = None, outside
                elif middle.module.capture and not middle.module.enabled and middle.module.in_range(middle.level):
                    middle.module.target = x.detach().index_select(0, generated_rows)
        final = self.final_layer
        shift, scale = final.adaln_proj(time)
        x = modulate(final.norm(x), shift, scale, time_index)
        if patches is not None:
            generated = x.index_select(0, layout.video_rows[layout.video_conditions:])
            picture_out = patches.project(generated, final.video_out)
        else:
            picture_out = final.video_out(x.index_select(0, layout.video_rows).to(final.video_out.bias.dtype))
        sound_out = final.audio_out(x.index_select(0, layout.audio_rows).to(final.audio_out.bias.dtype))
        return picture_out, sound_out
