"""MediaPipe's 52 expression blendshapes from face landmarks (MLP mixer).

Ported from py-feat (MIT License), which ports Google's MediaPipe model (Apache-2.0).
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from latentflow.models.face.regions import BLENDSHAPE_INPUT

_EPS = 1.0132789611816406e-06


class MixerLayer(nn.Module):
    def __init__(self, width: int, tokens: int) -> None:
        super().__init__()
        self.mlp_token_mixing = nn.Sequential(nn.Conv2d(tokens, 384, 1), nn.ReLU(), nn.Identity(), nn.Conv2d(384, tokens, 1))
        self.mlp_channel_mixing = nn.Sequential(nn.Conv2d(width, 256, 1), nn.ReLU(), nn.Identity(), nn.Conv2d(256, width, 1))
        self.norm1 = nn.LayerNorm(width, bias=False, eps=_EPS)
        self.norm2 = nn.LayerNorm(width, bias=False, eps=_EPS)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.mlp_token_mixing(self.norm1(x))
        return x + self.mlp_channel_mixing(self.norm2(x).permute(0, 3, 2, 1)).permute(0, 3, 2, 1)


class Blendshapes(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(len(BLENDSHAPE_INPUT), 96, 1)
        self.conv2 = nn.Conv2d(2, 64, 1)
        self.extra_token = nn.Parameter(torch.zeros(1, 64, 1, 1))
        self.mlpmixer_blocks = nn.Sequential(*(MixerLayer(64, 97) for _ in range(4)))
        self.output_mlp = nn.Conv2d(64, 52, 1)

    def forward(self, landmarks: Tensor) -> Tensor:
        """All 478 landmarks (B, 478, 3) -> 52 scores in [0, 1]."""
        x = landmarks[:, list(BLENDSHAPE_INPUT), :2]
        x = x - x.mean(1, keepdim=True)
        x = x / x.norm(dim=2, keepdim=True).mean(1, keepdim=True).clamp(min=1e-6)
        x = self.conv1(x.unsqueeze(-2) * 0.5)
        x = self.conv2(x.permute(0, 3, 2, 1))
        x = torch.cat((self.extra_token.expand(x.shape[0], -1, -1, -1), x), dim=3)
        x = self.mlpmixer_blocks(x.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        return torch.sigmoid(self.output_mlp(x[:, :, :, :1])).flatten(1)


def load_blendshapes(path: Path, device: torch.device) -> Blendshapes:
    model = Blendshapes()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval().requires_grad_(False)
