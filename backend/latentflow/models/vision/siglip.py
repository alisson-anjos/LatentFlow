"""SigLIP vision tower (SO400M/14, 384 px). Tensor names follow the released ``model.safetensors``."""

from __future__ import annotations

from dataclasses import dataclass

import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.models.vision.layers import attend, split_heads


@dataclass(frozen=True)
class SigLipConfig:
    hidden: int = 1152
    mlp: int = 4304
    heads: int = 16
    depth: int = 27
    patch: int = 14
    image: int = 384
    eps: float = 1e-6


class Attention(nn.Module):
    def __init__(self, c: SigLipConfig) -> None:
        super().__init__()
        self.heads = c.heads
        self.k_proj, self.v_proj, self.q_proj, self.out_proj = (nn.Linear(c.hidden, c.hidden) for _ in range(4))

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = (split_heads(f(x), self.heads) for f in (self.q_proj, self.k_proj, self.v_proj))
        return self.out_proj(attend(q, k, v))


class MLP(nn.Module):
    def __init__(self, c: SigLipConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(c.hidden, c.mlp)
        self.fc2 = nn.Linear(c.mlp, c.hidden)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, c: SigLipConfig) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(c.hidden, eps=c.eps)
        self.self_attn = Attention(c)
        self.layer_norm2 = nn.LayerNorm(c.hidden, eps=c.eps)
        self.mlp = MLP(c)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class _Embeddings(nn.Module):
    def __init__(self, c: SigLipConfig) -> None:
        super().__init__()
        self.patch_embedding = nn.Conv2d(3, c.hidden, c.patch, stride=c.patch, padding="valid")
        self.position_embedding = nn.Embedding((c.image // c.patch) ** 2, c.hidden)


class _Encoder(nn.Module):
    def __init__(self, c: SigLipConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList(Block(c) for _ in range(c.depth))


class SigLipVision(nn.Module):
    mean = std = (0.5, 0.5, 0.5)

    def __init__(self, config: SigLipConfig = SigLipConfig()) -> None:
        super().__init__()
        self.config = config
        self.patch_size = config.patch
        self.fixed_size = config.image
        self.embeddings = _Embeddings(config)
        self.encoder = _Encoder(config)
        self.post_layernorm = nn.LayerNorm(config.hidden, eps=config.eps)

    def forward(self, pixels: Tensor, layers: list[int]) -> list[tuple[Tensor, Tensor]]:
        x = self.embeddings.patch_embedding(pixels).flatten(2).transpose(1, 2)
        x = x + self.embeddings.position_embedding.weight[None]
        out = []
        for index, block in enumerate(self.encoder.layers):
            x = block(x)
            if index in layers:
                y = self.post_layernorm(x)
                out.append((y.mean(dim=1, keepdim=True), y))  # no class token: the mean stands in for it
        return out
