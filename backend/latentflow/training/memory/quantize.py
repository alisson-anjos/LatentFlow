"""Compressed storage for frozen linear weights. They are expanded again for every multiplication; LoRA
weights stay in full precision, so only the base model loses accuracy."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.models.common.convrot import rotate_groups

#: the 16 levels of NF4 (normal-float 4 bit, from the QLoRA paper)
_NF4_LEVELS = (-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
               -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
               0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0)
_NF4_BLOCK = 64


def _fp8(weight: Tensor) -> tuple[Tensor, Tensor | None]:
    return weight.to(torch.float8_e4m3fn), None


def _fp8_scaled(weight: Tensor) -> tuple[Tensor, Tensor]:
    scale = weight.float().abs().amax().clamp(min=1e-12) / 448.0
    return (weight.float() / scale).to(torch.float8_e4m3fn), scale


def _int8(weight: Tensor) -> tuple[Tensor, Tensor]:
    scale = weight.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
    return (weight.float() / scale).round().clamp(-127, 127).to(torch.int8), scale


def _rotation_group(inputs: int) -> int:
    """The largest power of four up to 256 that divides the input size (1: no rotation)."""
    return next((size for size in (256, 64, 16, 4) if inputs % size == 0), 1)


def _int8_convrot(weight: Tensor) -> tuple[Tensor, Tensor]:
    """int8 after a block diagonal Hadamard rotation, which evens out the values within every row."""
    group = _rotation_group(weight.shape[1])
    return _int8(rotate_groups(weight.float(), group) if group > 1 else weight)


def _expand_convrot(stored: Tensor, scale: Tensor, shape: torch.Size) -> Tensor:
    value = stored.float() * scale
    group = _rotation_group(shape[1])
    return rotate_groups(value, group) if group > 1 else value  # the matrix is its own inverse


def _nf4(weight: Tensor) -> tuple[Tensor, Tensor]:
    flat = F.pad(weight.float().flatten(), (0, -weight.numel() % _NF4_BLOCK)).view(-1, _NF4_BLOCK)
    scale = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    levels = flat.new_tensor(_NF4_LEVELS)
    boundaries = (levels[1:] + levels[:-1]) / 2
    codes = torch.bucketize(flat / scale, boundaries).to(torch.uint8).view(-1, 2)
    return codes[:, 0] | (codes[:, 1] << 4), scale


def _expand_scaled(stored: Tensor, scale: Tensor | None, shape: torch.Size) -> Tensor:
    value = stored.to(torch.float32)
    return value if scale is None else value * scale


def _expand_nf4(stored: Tensor, scale: Tensor, shape: torch.Size) -> Tensor:
    codes = torch.stack((stored & 15, stored >> 4), dim=1).view(-1, _NF4_BLOCK)
    values = scale.new_tensor(_NF4_LEVELS, dtype=torch.float32)[codes.long()] * scale
    return values.flatten()[: shape.numel()].view(shape)


#: Quantization option of the Generative Backbone -> (compress, expand)
QUANTIZATIONS: dict[str, tuple[Callable, Callable]] = {
    "fp8_e4m3": (_fp8, _expand_scaled),
    "fp8_scaled": (_fp8_scaled, _expand_scaled),
    "qint8 (quanto)": (_int8, _expand_scaled),
    "int8convrot": (_int8_convrot, _expand_convrot),
    "nf4 (QLoRA)": (_nf4, _expand_nf4),
}


class QuantizedLinear(nn.Linear):
    """An ``nn.Linear`` (so LoRA can wrap it) whose weight is stored compressed."""

    def __init__(self, source: nn.Linear, kind: str, device: torch.device) -> None:
        nn.Module.__init__(self)
        compress, self._expand = QUANTIZATIONS[kind]
        weight = source.weight.detach().to(device)
        self.in_features, self.out_features = source.in_features, source.out_features
        self._shape, self._dtype = weight.shape, weight.dtype
        stored, scale = compress(weight)
        self.register_buffer("stored", stored)
        self.register_buffer("scale", scale)
        bias = None if source.bias is None else nn.Parameter(source.bias.detach().to(device), requires_grad=False)
        self.register_parameter("bias", bias)

    @property
    def weight(self) -> Tensor:
        return self._expand(self.stored, self.scale, self._shape).to(self._dtype)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


def quantize_linear(module: nn.Linear, kind: str, device: torch.device) -> QuantizedLinear:
    if kind not in QUANTIZATIONS:
        raise RuntimeError(f"Quantization '{kind}' is not implemented. Available: {', '.join(QUANTIZATIONS)}.")
    return QuantizedLinear(module, kind, device)
