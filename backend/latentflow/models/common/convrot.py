"""Pre-quantized int8 linear layers in the layout ComfyUI publishes (``int8_tensorwise``, optionally "ConvRot":
the weight was multiplied by a block diagonal Hadamard matrix before rounding).

Since the Hadamard matrix used is symmetric and orthogonal, ``x @ W.T == (x @ H) @ (q * scale).T``: the input is
rotated and then multiplied with the expanded int8 weight. Activations stay in floating point."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_H4 = ((1.0, 1.0, 1.0, -1.0), (1.0, 1.0, -1.0, 1.0), (1.0, -1.0, 1.0, 1.0), (-1.0, 1.0, 1.0, 1.0))
_MATRICES: dict[tuple[int, str], Tensor] = {}


def hadamard(size: int, device: torch.device) -> Tensor:
    """The normalised regular Hadamard matrix whose size is a power of four."""
    key = (size, str(device))
    if key not in _MATRICES:
        base = torch.tensor(_H4, device=device)
        matrix = base
        while matrix.shape[0] < size:
            matrix = torch.kron(matrix, base)
        if matrix.shape[0] != size:
            raise ValueError(f"The rotation group size must be a power of four, not {size}.")
        _MATRICES[key] = matrix / size**0.5
    return _MATRICES[key]


def rotate_groups(x: Tensor, size: int) -> Tensor:
    """Multiply every consecutive group of ``size`` features with the Hadamard matrix."""
    grouped = x.reshape(*x.shape[:-1], x.shape[-1] // size, size)
    return (grouped @ hadamard(size, x.device).to(x.dtype)).reshape(x.shape)


class _FrozenInt8(torch.autograd.Function):
    """``x @ (q * scale).T`` without keeping the expanded weight alive until the backward pass."""

    @staticmethod
    def forward(ctx, x: Tensor, stored: Tensor, scale: Tensor) -> Tensor:
        ctx.save_for_backward(stored, scale)
        return F.linear(x, stored.to(x.dtype) * scale.to(x.dtype))

    @staticmethod
    def backward(ctx, gradient: Tensor):
        stored, scale = ctx.saved_tensors
        return gradient @ (stored.to(gradient.dtype) * scale.to(gradient.dtype)), None, None


class ConvRotLinear(nn.Linear):
    """A frozen ``nn.Linear`` (so LoRA can wrap it) with an int8 weight and one scale per output."""

    def __init__(self, in_features: int, out_features: int, bias: bool, group: int) -> None:
        nn.Module.__init__(self)
        if group and in_features % group:
            raise ValueError(f"{in_features} inputs cannot be split into rotation groups of {group}.")
        self.in_features, self.out_features, self.group = in_features, out_features, group
        self.register_buffer("stored", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scale", torch.empty(out_features, 1, dtype=torch.float32))
        self.register_parameter("bias", nn.Parameter(torch.empty(out_features), requires_grad=False) if bias else None)

    @property
    def weight(self) -> Tensor:
        """The weight expanded to bfloat16 in the original basis."""
        value = self.stored.float() * self.scale.float()
        return (rotate_groups(value, self.group) if self.group else value).to(torch.bfloat16)

    def forward(self, x: Tensor) -> Tensor:
        rotated = rotate_groups(x.float(), self.group).to(x.dtype) if self.group else x
        out = _FrozenInt8.apply(rotated, self.stored, self.scale)
        return out if self.bias is None else out + self.bias.to(out.dtype)


def int8_markers(files: list[Path]) -> dict[str, int]:
    """Names of the quantized layers in the checkpoint -> rotation group size (0 for no rotation)."""
    from safetensors import safe_open

    found: dict[str, int] = {}
    for file in files:
        with safe_open(str(file), framework="pt") as handle:
            raw = (handle.metadata() or {}).get("_quantization_metadata")
            layers = json.loads(raw).get("layers", {}) if raw else {}
            for key in handle.keys():
                if key.endswith(".comfy_quant"):
                    layers[key.removesuffix(".comfy_quant")] = json.loads(bytes(handle.get_tensor(key).tolist()))
            for name, marker in layers.items():
                if marker.get("format") != "int8_tensorwise":
                    raise RuntimeError(f"Quantization format '{marker.get('format')}' is not supported (only int8).")
                settings = {**marker.get("params", {}), **marker}
                found[name] = int(settings.get("convrot_groupsize", 256)) if settings.get("convrot") else 0
    return found


def use_int8_layers(model: nn.Module, markers: dict[str, int]) -> nn.Module:
    """Replace the marked layers of a freshly built module with int8 ones."""
    for name, group in markers.items():
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        old = getattr(parent, leaf)
        setattr(parent, leaf, ConvRotLinear(old.in_features, old.out_features, old.bias is not None, group))
    return model


def int8_key(name: str, markers: dict[str, int]) -> str:
    """Checkpoint tensor name -> module tensor name. Markers and loader hints get a ``skip:`` prefix."""
    if name.endswith((".comfy_quant", ".comfy_attention.config")):
        return f"skip:{name}"
    layer, _, leaf = name.rpartition(".")
    if layer in markers and leaf in ("weight", "weight_scale"):
        return f"{layer}.{'stored' if leaf == 'weight' else 'scale'}"
    return name
