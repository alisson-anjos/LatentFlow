"""The FLUX.2 diffusion transformer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from latentflow.models.flux2_native.blocks import DoubleStreamBlock, SingleStreamBlock
from latentflow.models.flux2_native.layers import Modulation, PositionEmbedder, timestep_embedding


@dataclass(frozen=True)
class Flux2Config:
    in_channels: int = 128
    context_dim: int = 7680
    hidden_size: int = 3072
    num_heads: int = 24
    depth: int = 5
    depth_single: int = 20
    axes_dim: tuple[int, ...] = (32, 32, 32, 32)
    theta: int = 2000
    mlp_ratio: float = 3.0
    guidance_embed: bool = False


KLEIN_4B = Flux2Config()
KLEIN_9B = Flux2Config(context_dim=12288, hidden_size=4096, num_heads=32, depth=8, depth_single=24)


class MLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden: int) -> None:
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden, bias=False)
        self.out_layer = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(F.silu(self.in_layer(x)))


class LastLayer(nn.Module):
    def __init__(self, hidden: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden, out_channels, bias=False)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden, bias=False))

    def forward(self, x: Tensor, vec: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(vec)[:, None, :].chunk(2, dim=-1)
        return self.linear((1 + scale) * self.norm_final(x) + shift)


class Flux2Transformer(nn.Module):
    def __init__(self, config: Flux2Config = KLEIN_4B) -> None:
        super().__init__()
        self.config = config
        hidden, heads = config.hidden_size, config.num_heads
        if sum(config.axes_dim) != hidden // heads:
            raise ValueError("Position axes must add up to the head dimension.")
        self.gradient_checkpointing = False
        self.gradient_checkpoint_blocks: int | None = None
        self.block_runner = None  # set to wrap every block call (block swapping)
        self.pe_embedder = PositionEmbedder(config.axes_dim, config.theta)
        self.img_in = nn.Linear(config.in_channels, hidden, bias=False)
        self.time_in = MLPEmbedder(256, hidden)
        self.txt_in = nn.Linear(config.context_dim, hidden, bias=False)
        if config.guidance_embed:
            self.guidance_in = MLPEmbedder(256, hidden)
        self.double_blocks = nn.ModuleList(DoubleStreamBlock(hidden, heads, config.mlp_ratio) for _ in range(config.depth))
        self.single_blocks = nn.ModuleList(SingleStreamBlock(hidden, heads, config.mlp_ratio) for _ in range(config.depth_single))
        self.double_stream_modulation_img = Modulation(hidden, sets=2)
        self.double_stream_modulation_txt = Modulation(hidden, sets=2)
        self.single_stream_modulation = Modulation(hidden, sets=1)
        self.final_layer = LastLayer(hidden, config.in_channels)

    def _run(self, block: nn.Module, block_index: int, *args):
        call = block if self.block_runner is None else (lambda *inputs: self.block_runner(block, *inputs))
        limit = self.gradient_checkpoint_blocks
        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled() and (limit is None or block_index < limit)
        if use_ckpt:
            return checkpoint(call, *args, use_reentrant=False)
        return call(*args)

    def forward(self, x: Tensor, x_ids: Tensor, timesteps: Tensor, ctx: Tensor, ctx_ids: Tensor,
                guidance: Tensor | None = None) -> Tensor:
        """x: (B, L, 128) latent tokens; *_ids: (B, L, 4) positions (t, h, w, l); timesteps in [0, 1]."""
        vec = self.time_in(timestep_embedding(timesteps, 256).to(self.img_in.weight.dtype))
        if self.config.guidance_embed:
            vec = vec + self.guidance_in(timestep_embedding(guidance, 256).to(vec.dtype))
        img_mods = self.double_stream_modulation_img(vec)
        txt_mods = self.double_stream_modulation_txt(vec)
        single_mod = self.single_stream_modulation(vec)[0]

        img, txt = self.img_in(x), self.txt_in(ctx)
        rotations = torch.cat((self.pe_embedder(ctx_ids), self.pe_embedder(x_ids)), dim=2)
        double_count = len(self.double_blocks)
        for idx, block in enumerate(self.double_blocks):
            img, txt = self._run(block, idx, img, txt, rotations, img_mods, txt_mods)
        joined = torch.cat((txt, img), dim=1)
        for idx, block in enumerate(self.single_blocks):
            joined = self._run(block, double_count + idx, joined, rotations, single_mod)
        return self.final_layer(joined[:, txt.shape[1] :], vec)
