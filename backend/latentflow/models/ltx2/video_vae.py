"""The LTX-2.5 video encoder: causal 3D convolutions with pixel norm, reaching 32x in space and 8x in time.
A clip of ``8 k + 1`` frames becomes ``k + 1`` latent frames of 128 channels."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.core.cancel import check

PATCH = 4
TIME_STRIDE, SPACE_STRIDE = 8, 32
CHANNELS = 128
#: (residual layers, or the stride of a downsampling step with its channel multiplier)
BLOCKS = (4, ((1, 2, 2), 2), 6, ((2, 1, 1), 2), 4, ((2, 2, 2), 2), 2, ((2, 2, 2), 1), 2)


def pixel_norm(x: Tensor) -> Tensor:
    return x / torch.sqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-8)


class CausalConv(nn.Module):
    """3x3x3 convolution; the first frame is repeated instead of looking ahead."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(inputs, outputs, 3, padding=(0, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(torch.cat((x[:, :, :1].repeat(1, 1, 2, 1, 1), x), dim=2))


class ResnetBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv1, self.conv2 = CausalConv(width, width), CausalConv(width, width)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(F.silu(pixel_norm(x)))
        return x + self.conv2(F.silu(pixel_norm(h)))


class ResnetStack(nn.Module):
    def __init__(self, width: int, layers: int) -> None:
        super().__init__()
        self.res_blocks = nn.ModuleList(ResnetBlock(width) for _ in range(layers))

    def forward(self, x: Tensor) -> Tensor:
        for block in self.res_blocks:
            x = block(x)
        return x


def space_to_depth(x: Tensor, stride: tuple[int, int, int]) -> Tensor:
    batch, channels, frames, height, width = x.shape
    t, h, w = stride
    x = x.reshape(batch, channels, frames // t, t, height // h, h, width // w, w).permute(0, 1, 3, 5, 7, 2, 4, 6)
    return x.reshape(batch, channels * t * h * w, frames // t, height // h, width // w)


class Downsample(nn.Module):
    """A convolution folded into the channel axis, added to the averaged, folded input."""

    def __init__(self, inputs: int, outputs: int, stride: tuple[int, int, int]) -> None:
        super().__init__()
        folded = stride[0] * stride[1] * stride[2]
        self.stride, self.outputs = stride, outputs
        self.group = inputs * folded // outputs
        self.conv = CausalConv(inputs, outputs // folded)

    def forward(self, x: Tensor) -> Tensor:
        if self.stride[0] == 2:
            x = torch.cat((x[:, :, :1], x), dim=2)
        skip = space_to_depth(x, self.stride)
        skip = skip.reshape(skip.shape[0], self.outputs, self.group, *skip.shape[2:]).mean(dim=2)
        return space_to_depth(self.conv(x), self.stride) + skip


class _Statistics(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for name in ("std-of-means", "mean-of-means"):
            self.register_parameter(name, nn.Parameter(torch.zeros(CHANNELS), requires_grad=False))

    def normalise(self, x: Tensor) -> Tensor:
        view = lambda name: getattr(self, name).view(1, -1, 1, 1, 1).to(x)
        return (x - view("mean-of-means")) / view("std-of-means")


class _Encoder(nn.Module):
    def __init__(self, base: int, blocks: tuple) -> None:
        super().__init__()
        self.conv_in = CausalConv(3 * PATCH * PATCH, base)
        width = base
        self.down_blocks = nn.ModuleList()
        for block in blocks:
            if isinstance(block, int):
                self.down_blocks.append(ResnetStack(width, block))
            else:
                stride, multiplier = block
                self.down_blocks.append(Downsample(width, width * multiplier, stride))
                width *= multiplier
        self.conv_out = CausalConv(width, CHANNELS + 1)  # one shared log variance after the means

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_in(x)
        for block in self.down_blocks:
            check()
            x = block(x)
        return self.conv_out(F.silu(pixel_norm(x)))


class VideoEncoder(nn.Module):
    def __init__(self, base: int = CHANNELS, blocks: tuple = BLOCKS) -> None:
        super().__init__()
        self.encoder = _Encoder(base, blocks)
        self.per_channel_statistics = _Statistics()

    def forward(self, video: Tensor) -> Tensor:
        """(B, 3, 8 k + 1, H, W) in [-1, 1] -> normalised latent means (B, 128, k + 1, H / 32, W / 32)."""
        video = video[:, :, : 1 + (video.shape[2] - 1) // TIME_STRIDE * TIME_STRIDE]
        batch, channels, frames, height, width = video.shape
        # patches are folded with the width offset before the height offset
        x = video.reshape(batch, channels, frames, height // PATCH, PATCH, width // PATCH, PATCH).permute(0, 1, 6, 4, 2, 3, 5)
        x = x.reshape(batch, channels * PATCH * PATCH, frames, height // PATCH, width // PATCH)
        return self.per_channel_statistics.normalise(self.encoder(x)[:, :CHANNELS])
