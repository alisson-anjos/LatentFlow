"""MediaPipe Face Mesh V2: 478 3D landmarks of a 256 px face crop.

Architecture written out from Google's MediaPipe model (Apache-2.0); weights are the PyTorch conversion
published as ``py-feat/mp_facemesh_v2``.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

SIZE = 256
LANDMARKS = 478
#: output channels of the first stage and of the six stages that each start by halving the resolution
STEM_BLOCKS = 4
STAGES = (32, 64, 128, 128, 128, 128)
BLOCKS_PER_STAGE = 4


class Block(nn.Module):
    """Bottleneck with a depthwise convolution and a residual; the first block of a stage downsamples."""

    def __init__(self, inputs: int, outputs: int, down: bool) -> None:
        super().__init__()
        middle = outputs // 2
        self.down = down
        self.reduce = nn.Conv2d(inputs, middle, 2 if down else 1, stride=2 if down else 1)
        self.inner = nn.PReLU(middle)
        self.depthwise = nn.Conv2d(middle, middle, 3, padding=1, groups=middle)
        self.expand = nn.Conv2d(middle, outputs, 1)
        self.outer = nn.PReLU(outputs)

    def forward(self, x: Tensor) -> Tensor:
        skip = F.max_pool2d(x, 2) if self.down else x
        main = self.expand(self.depthwise(self.inner(self.reduce(x))))
        missing = main.shape[1] - skip.shape[1]
        if missing:
            skip = F.pad(skip, (0, 0, 0, 0, 0, missing))
        return self.outer(skip + main)


class FaceMesh(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, stride=2)
        self.stem_act = nn.PReLU(16)
        blocks = [Block(16, 16, False) for _ in range(STEM_BLOCKS)]
        previous = 16
        for width in STAGES:
            blocks.append(Block(previous, width, True))
            blocks += [Block(width, width, False) for _ in range(BLOCKS_PER_STAGE)]
            previous = width
        self.blocks = nn.ModuleList(blocks)
        self.tongue = nn.Conv2d(previous, 1, 2)  # tongue-out score, unused here
        self.presence = nn.Conv2d(previous, 1, 2)  # logit: is this crop a face
        self.landmarks = nn.Conv2d(previous, LANDMARKS * 3, 2)

    def forward(self, pixels: Tensor) -> tuple[Tensor, Tensor]:
        """RGB crops in [0, 1] -> landmarks (B, 478, 3) in crop pixels and face presence in [0, 1]."""
        x = self.stem_act(self.stem(F.pad(pixels, (0, 1, 0, 1))))
        for block in self.blocks:
            x = block(x)
        points = self.landmarks(x).reshape(pixels.shape[0], LANDMARKS, 3)
        return points, torch.sigmoid(self.presence(x)).reshape(pixels.shape[0])

    # --- weights ------------------------------------------------------------------
    def convolutions(self) -> list[nn.Conv2d]:
        inner = [c for b in self.blocks for c in (b.reduce, b.depthwise, b.expand)]
        return [self.stem, *inner, self.tongue, self.presence, self.landmarks]

    def activations(self) -> list[nn.PReLU]:
        return [self.stem_act, *(a for b in self.blocks for a in (b.inner, b.outer))]


def _archive_tensors(path: Path) -> tuple[list[tuple[Tensor, Tensor]], list[Tensor]]:
    """The published file is a TorchScript archive without readable names: its convolution weights and PReLU
    slopes are read in execution order. The archive is only a container here; ``FaceMesh`` does the math."""
    graph = torch.jit.freeze(torch.jit.load(str(path), map_location="cpu").eval()).inlined_graph
    convolutions, slopes = [], []
    for node in graph.nodes():
        inputs = list(node.inputs())
        if node.kind() == "aten::_convolution":
            convolutions.append((inputs[1].toIValue(), inputs[2].toIValue()))
        elif node.kind() == "aten::mul":
            value = inputs[1].toIValue() if inputs[1].node().kind() == "prim::Constant" else None
            if torch.is_tensor(value) and value.ndim == 4:
                slopes.append(value.flatten())
    return convolutions, slopes


def load_face_mesh(path: Path, device: torch.device) -> FaceMesh:
    model = FaceMesh()
    convolutions, slopes = _archive_tensors(path)
    layers, activations = model.convolutions(), model.activations()
    if len(convolutions) != len(layers) or len(slopes) != len(activations):
        raise RuntimeError(f"Face mesh file does not match: {len(convolutions)} convolutions, {len(slopes)} activations.")
    with torch.no_grad():
        for layer, (weight, bias) in zip(layers, convolutions):
            if layer.weight.shape != weight.shape or layer.bias.shape != bias.shape:
                raise RuntimeError(f"Face mesh file does not match: {tuple(weight.shape)} for {tuple(layer.weight.shape)}.")
            layer.weight.copy_(weight)
            layer.bias.copy_(bias)
        for activation, slope in zip(activations, slopes):
            activation.weight.copy_(slope)
    return model.to(device).eval().requires_grad_(False)
