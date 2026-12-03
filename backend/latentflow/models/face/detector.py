"""RetinaFace with a MobileNet 0.25 backbone.

Architecture and weights follow biubug6/Pytorch_Retinaface (MIT License), as published in ``py-feat/retinaface``.
"""

from __future__ import annotations

import math
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_MIN_SIZES = ((16, 32), (64, 128), (256, 512))
_STEPS = (8, 16, 32)
_VARIANCE = (0.1, 0.2)
_MEAN_BGR = (104.0, 117.0, 123.0)
_LEAK = 0.1


def _conv(inputs: int, outputs: int, kernel: int = 3, stride: int = 1, activate: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, bias=False), nn.BatchNorm2d(outputs)]
    if activate:
        layers.append(nn.LeakyReLU(_LEAK))
    return nn.Sequential(*layers)


def _separable(inputs: int, outputs: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, inputs, 3, stride, 1, groups=inputs, bias=False), nn.BatchNorm2d(inputs), nn.LeakyReLU(_LEAK),
        nn.Conv2d(inputs, outputs, 1, 1, 0, bias=False), nn.BatchNorm2d(outputs), nn.LeakyReLU(_LEAK))


class Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stage1 = nn.Sequential(_conv(3, 8, stride=2), _separable(8, 16, 1), _separable(16, 32, 2),
                                    _separable(32, 32, 1), _separable(32, 64, 2), _separable(64, 64, 1))
        self.stage2 = nn.Sequential(_separable(64, 128, 2), *(_separable(128, 128, 1) for _ in range(5)))
        self.stage3 = nn.Sequential(_separable(128, 256, 2), _separable(256, 256, 1))

    def forward(self, x: Tensor) -> list[Tensor]:
        first = self.stage1(x)
        second = self.stage2(first)
        return [first, second, self.stage3(second)]


class FPN(nn.Module):
    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.output1, self.output2, self.output3 = (_conv(c, width, 1) for c in (64, 128, 256))
        self.merge1, self.merge2 = _conv(width, width), _conv(width, width)

    def forward(self, features: list[Tensor]) -> list[Tensor]:
        a, b, c = self.output1(features[0]), self.output2(features[1]), self.output3(features[2])
        b = self.merge2(b + F.interpolate(c, size=b.shape[-2:], mode="nearest"))
        a = self.merge1(a + F.interpolate(b, size=a.shape[-2:], mode="nearest"))
        return [a, b, c]


class SSH(nn.Module):
    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.conv3X3 = _conv(width, width // 2, activate=False)
        self.conv5X5_1, self.conv5X5_2 = _conv(width, width // 4), _conv(width // 4, width // 4, activate=False)
        self.conv7X7_2, self.conv7x7_3 = _conv(width // 4, width // 4), _conv(width // 4, width // 4, activate=False)

    def forward(self, x: Tensor) -> Tensor:
        three = self.conv3X3(x)
        five_a = self.conv5X5_1(x)
        return F.relu(torch.cat((three, self.conv5X5_2(five_a), self.conv7x7_3(self.conv7X7_2(five_a))), dim=1))


class Head(nn.Module):
    def __init__(self, values: int) -> None:
        super().__init__()
        self.values = values
        self.conv1x1 = nn.Conv2d(64, 2 * values, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv1x1(x).permute(0, 2, 3, 1).reshape(x.shape[0], -1, self.values)


def priors(height: int, width: int, device: torch.device) -> Tensor:
    """Anchor boxes (cx, cy, w, h) relative to the image, in the order the heads emit them."""
    boxes = []
    for sizes, step in zip(_MIN_SIZES, _STEPS):
        for row, col in product(range(math.ceil(height / step)), range(math.ceil(width / step))):
            boxes += [((col + 0.5) * step / width, (row + 0.5) * step / height, s / width, s / height) for s in sizes]
    return torch.tensor(boxes, dtype=torch.float32, device=device)


class RetinaFace(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = Backbone()
        self.fpn = FPN()
        self.ssh1, self.ssh2, self.ssh3 = SSH(), SSH(), SSH()
        self.ClassHead = nn.ModuleList(Head(2) for _ in range(3))
        self.BboxHead = nn.ModuleList(Head(4) for _ in range(3))
        self.LandmarkHead = nn.ModuleList(Head(10) for _ in range(3))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        features = [ssh(f) for ssh, f in zip((self.ssh1, self.ssh2, self.ssh3), self.fpn(self.body(x)))]
        boxes, scores, points = (torch.cat([h(f) for h, f in zip(heads, features)], dim=1)
                                 for heads in (self.BboxHead, self.ClassHead, self.LandmarkHead))
        return boxes, scores.softmax(-1)[..., 1], points

    @torch.no_grad()
    def best_face(self, image: Tensor, threshold: float = 0.6) -> tuple[Tensor, Tensor] | None:
        """For one RGB image (1, 3, H, W) in [0, 1]: the most confident face as (x1, y1, x2, y2) and its five
        points (5, 2), both in pixels; None when no face reaches ``threshold``."""
        height, width = image.shape[-2:]
        mean = image.new_tensor(_MEAN_BGR).view(1, 3, 1, 1)
        boxes, scores, points = self((image.float().flip(1) * 255.0) - mean)
        best = int(scores[0].argmax())
        if float(scores[0, best]) < threshold:
            return None
        anchor = priors(height, width, image.device)[best]
        centre = anchor[:2] + boxes[0, best, :2] * _VARIANCE[0] * anchor[2:]
        size = anchor[2:] * torch.exp(boxes[0, best, 2:] * _VARIANCE[1])
        scale = image.new_tensor((width, height))
        box = torch.cat(((centre - size / 2) * scale, (centre + size / 2) * scale))
        five = (anchor[:2] + points[0, best].reshape(5, 2) * _VARIANCE[0] * anchor[2:]) * scale
        return box, five


def load_detector(path: Path, device: torch.device) -> RetinaFace:
    model = RetinaFace()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return model.to(device).eval().requires_grad_(False)
