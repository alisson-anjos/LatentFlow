"""Turns the Gemma hidden states into the context of each stream: a projection of every layer's output and a
small transformer in which learned registers take the place of padding."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from latentflow.models.ltx2.layers import Angles, Attention, FeedForward, angles, rms

CONNECTOR_POSITIONS = (4096,)


class _Block(nn.Module):
    def __init__(self, width: int, heads: int, head_dim: int) -> None:
        super().__init__()
        self.attn1 = Attention(width, heads, head_dim)
        self.ff = FeedForward(width)

    def forward(self, x: Tensor, positions: Angles) -> Tensor:
        x = x + self.attn1(rms(x), positions=positions)
        return x + self.ff(rms(x))


class Connector(nn.Module):
    def __init__(self, heads: int, head_dim: int, layers: int, registers: int) -> None:
        super().__init__()
        self.heads, self.width = heads, heads * head_dim
        self.learnable_registers = nn.Parameter(torch.zeros(registers, self.width))
        self.transformer_1d_blocks = nn.ModuleList(_Block(self.width, heads, head_dim) for _ in range(layers))

    def forward(self, features: Tensor) -> Tensor:
        """``features``: (1, real tokens, width). The sequence is filled up to a multiple of the register count
        with registers (by position) and returned whole."""
        count = self.learnable_registers.shape[0]
        length = features.shape[1]
        total = max(count, math.ceil(length / count) * count)
        return self.run(features, total)

    def run(self, features: Tensor, total: int) -> Tensor:
        registers = self.learnable_registers.to(features.dtype).repeat(total // self.learnable_registers.shape[0], 1)
        x = torch.cat((features, registers[features.shape[1] :].unsqueeze(0).expand(features.shape[0], -1, -1)), dim=1)
        index = torch.arange(total, dtype=torch.float32, device=x.device)[None, None]
        positions = angles(index, self.width, self.heads, CONNECTOR_POSITIONS)
        for block in self.transformer_1d_blocks:
            x = block(x, positions)
        return rms(x)


class FeatureProjection(nn.Module):
    """Every Gemma layer output, normalised per token and layer, concatenated and projected."""

    def __init__(self, hidden: int = 3840, layers: int = 49, video: int = 4096, audio: int = 2048) -> None:
        super().__init__()
        self.hidden = hidden
        self.video_aggregate_embed = nn.Linear(hidden * layers, video)
        self.audio_aggregate_embed = nn.Linear(hidden * layers, audio)

    def forward(self, states: list[Tensor]) -> tuple[Tensor, Tensor]:
        """``states``: the layer outputs, each (1, tokens, hidden), without padding."""
        stacked = torch.stack([s.float() for s in states], dim=-1)
        normed = stacked * torch.rsqrt(stacked.pow(2).mean(dim=2, keepdim=True) + 1e-6)
        normed = normed.flatten(2)
        weight = self.video_aggregate_embed.weight
        video = self.video_aggregate_embed((normed * math.sqrt(weight.shape[0] / self.hidden)).to(weight.dtype))
        weight = self.audio_aggregate_embed.weight
        audio = self.audio_aggregate_embed((normed * math.sqrt(weight.shape[0] / self.hidden)).to(weight.dtype))
        return video, audio
