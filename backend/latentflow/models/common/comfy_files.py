"""Reading ``.safetensors`` files quantized for ComfyUI back into ordinary floating point.

Supported layer formats: ``float8_e4m3fn`` (with or without a scale), ``int8_tensorwise`` (with or without
ConvRot) and ``nvfp4`` (4 bit values with block and tensor scales). Anything else is refused by name."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor

from latentflow.models.common.convrot import rotate_groups

SUPPORTED = ("float8_e4m3fn", "int8_tensorwise", "nvfp4")
_SIDE = ("comfy_quant", "weight_scale", "weight_scale_2", "input_scale", "pre_quant_scale")
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_BLOCK = 16


def checkpoint_keys(handle) -> list[str]:
    """Visit tensors in file order when the installed reader exposes their offsets."""
    offset_keys = getattr(handle, "offset_keys", None)
    return list(offset_keys() if offset_keys is not None else handle.keys())


def from_tiled(scales: Tensor, rows: int, columns: int) -> Tensor:
    """Block scales stored in the cuBLAS tiled order (tiles of 128 rows by 4 columns) -> (rows, columns)."""
    tall, wide = -(-rows // 128), -(-columns // 4)
    tiles = scales.reshape(-1, 32, 4, 4).transpose(1, 2).reshape(tall, wide, 4, 32, 4)
    return tiles.reshape(tall, wide, 128, 4).permute(0, 2, 1, 3).reshape(tall * 128, wide * 4)[:rows, :columns]


def decode_nvfp4(packed: Tensor, block_scales: Tensor, tensor_scale: Tensor) -> Tensor:
    rows, half = packed.shape
    table = torch.tensor(_E2M1, device=packed.device)
    codes = torch.stack([packed >> 4, packed & 0x0F], dim=-1).reshape(rows, half * 2)
    values = table[codes.long()].reshape(rows, -1, _BLOCK)
    scales = from_tiled(block_scales, rows, values.shape[1]).float() * tensor_scale.float()
    return (values * scales[:, :, None]).reshape(rows, half * 2)


class ComfyFile:
    """One open file. ``names()`` are the real tensors; ``tensor()`` returns quantized ones as float32.
    Layers in a format listed in ``keep`` are left as stored, side tensors included, for layers that read them."""

    def __init__(self, path: Path, device: torch.device | str = "cpu", keep: tuple[str, ...] = ()) -> None:
        from safetensors import safe_open

        self.path = Path(path)
        self.handle = safe_open(str(path), framework="pt", device=str(device))
        self.ordered_keys = checkpoint_keys(self.handle)
        self.keys = set(self.ordered_keys)
        self.metadata = self.handle.metadata() or {}
        self.formats = self._formats()
        self.kept = {layer for layer, d in self.formats.items() if d.get("format") in keep}

    def _formats(self) -> dict[str, dict]:
        """Quantized layer name -> its description."""
        found: dict[str, dict] = {}
        listed = self.metadata.get("_quantization_metadata")
        if listed:
            found.update(json.loads(listed).get("layers", {}))
        descriptors = [key for key in self.ordered_keys if key.endswith(".comfy_quant")]
        if descriptors:
            from safetensors import safe_open

            # These tiny CPU descriptors drive Python logic. Avoid a GPU transfer and sync for each one.
            with safe_open(str(self.path), framework="pt", device="cpu") as header:
                for key in descriptors:
                    found[key.removesuffix(".comfy_quant")] = json.loads(bytes(header.get_tensor(key).tolist()).decode())
        for key in self.keys:  # older scaled fp8 files carry a scale but no description
            if key.endswith(".weight_scale"):
                layer = key.removesuffix(".weight_scale")
                if layer not in found and self.handle.get_slice(f"{layer}.weight").get_dtype() == "F8_E4M3":
                    found[layer] = {"format": "float8_e4m3fn"}
        unknown = sorted({d.get("format") for d in found.values()} - set(SUPPORTED))
        if unknown:
            raise RuntimeError(f"{self.path.name}: quantization format {', '.join(map(str, unknown))} is not supported "
                               f"(supported: {', '.join(SUPPORTED)}).")
        return found

    def names(self) -> list[str]:
        side = {f"{layer}.{leaf}" for layer in self.formats for leaf in _SIDE
                if layer not in self.kept or leaf == "comfy_quant"}
        return [k for k in self.ordered_keys if k not in side and not k.endswith("scaled_fp8")]

    def quantized(self, key: str) -> bool:
        return key.endswith(".weight") and key.removesuffix(".weight") in self.formats

    def _side(self, layer: str, leaf: str) -> Tensor | None:
        key = f"{layer}.{leaf}"
        return self.handle.get_tensor(key) if key in self.keys else None

    def tensor(self, key: str) -> Tensor:
        value = self.handle.get_tensor(key)
        if not self.quantized(key) or key.removesuffix(".weight") in self.kept:
            return value
        layer = key.removesuffix(".weight")
        weight = self._expand(layer, value)
        smoothing = self._side(layer, "pre_quant_scale")
        # AWQ files scale the layer's input before the product: the same as scaling the columns of the weight
        return weight if smoothing is None else weight * smoothing.float()[None, :]

    def _expand(self, layer: str, value: Tensor) -> Tensor:
        description = self.formats[layer]
        kind, scale = description["format"], self._side(layer, "weight_scale")
        if kind == "float8_e4m3fn":
            return value.float() if scale is None else value.float() * scale.float()
        if scale is None:
            raise RuntimeError(f"{self.path.name}: '{layer}' is {kind} but has no weight_scale.")
        if kind == "nvfp4":
            return decode_nvfp4(value, scale, self._side(layer, "weight_scale_2"))
        settings = {**description.get("params", {}), **description}
        weight = value.float() * scale.float()
        return rotate_groups(weight, int(settings.get("convrot_groupsize", 256))) if settings.get("convrot") else weight
