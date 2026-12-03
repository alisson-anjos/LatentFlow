"""LPIPS with the VGG16 trunk (Zhang et al., BSD-2-Clause weights from richzhang/PerceptualSimilarity)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

#: channels per stage and the index of the activation whose output is compared
_PLAN = (64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512)
_TAPS = (3, 8, 15, 22, 29)
_CHANNELS = (64, 128, 256, 512, 512)


def _features() -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = 3
    for item in _PLAN:
        if item == "M":
            layers.append(nn.MaxPool2d(2, 2))
        else:
            layers += [nn.Conv2d(previous, item, 3, padding=1), nn.ReLU()]
            previous = item
    return nn.Sequential(*layers)


class LpipsVGG(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = _features()
        self.weights = nn.ParameterList(nn.Parameter(torch.zeros(1, c, 1, 1)) for c in _CHANNELS)
        self.register_buffer("shift", torch.tensor((-0.030, -0.088, -0.188)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("scale", torch.tensor((0.458, 0.448, 0.450)).view(1, 3, 1, 1), persistent=False)

    def _taps(self, x: Tensor) -> list[Tensor]:
        x = (x - self.shift.to(x.device, x.dtype)) / self.scale.to(x.device, x.dtype)
        out = []
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index in _TAPS:
                out.append(x / (x.pow(2).sum(dim=1, keepdim=True).sqrt() + 1e-10))
        return out

    def forward(self, first: Tensor, second: Tensor) -> Tensor:
        """Distance between two image batches in [-1, 1]."""
        total = first.new_zeros(())
        for weight, a, b in zip(self.weights, self._taps(first), self._taps(second)):
            total = total + ((a - b).pow(2) * weight.to(a.dtype)).sum(dim=1).mean()
        return total
