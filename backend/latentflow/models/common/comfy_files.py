"""Reading ``.safetensors`` files quantized for ComfyUI back into ordinary floating point.

Supported layer formats: ``float8_e4m3fn`` (with or without a scale), ``int8_tensorwise`` (with or without
ConvRot) and ``nvfp4`` (4 bit values with block and tensor scales). Anything else is refused by name."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor

from latentflow.models.common.convrot import rotate_groups

#: grouped W·A8 layouts (code width in bits); read back with the optional comfy_kitchen package
GROUPED_A8 = {"w3a8_int8": 3, "asym_w4a8_int8": 4, "w5a8_int8": 5, "w6a8_int8": 6}
_EXTENDED_2BIT = ("quip_e8p_2bit", "qtip_tcq_2bit", "dyn_124_qtip")
SUPPORTED = ("float8_e4m3fn", "float8_e5m2", "int8_tensorwise", "nvfp4", "convrot_w4a4", *GROUPED_A8, *_EXTENDED_2BIT)
_SIDE = ("comfy_quant", "weight_scale", "weight_scale_2", "input_scale", "pre_quant_scale", "weight_s_rel",
         "weight_s_channel", "weight_codebook",
         "weight_idx", "weight_signs", "weight_codebook_e8p", "weight_codebook_qtip",
         "weight_t4", "weight_s_rel_t4", "weight_s_channel_t4", "weight_codebook_t4",
         "weight_t2", "weight_s_rel_t2", "weight_s_channel_t2",
         "weight_t1", "weight_s_rel_t1", "weight_s_channel_t1",
         "weight_tier_id", "weight_tier_slot")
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


def to_tiled(scales: Tensor) -> Tensor:
    """(rows, columns) block scales -> the cuBLAS tiled order read by :func:`from_tiled`, padded to whole tiles."""
    rows, columns = scales.shape
    tall, wide = -(-rows // 128), -(-columns // 4)
    padded = scales.new_zeros(tall * 128, wide * 4)
    padded[:rows, :columns] = scales
    tiles = padded.reshape(tall, 128, wide, 4).permute(0, 2, 1, 3).reshape(tall * wide, 4, 32, 4)
    return tiles.transpose(1, 2).reshape(tall * 128, wide * 4)


_FP4_MAX, _FP8_MAX = 6.0, 448.0


def encode_nvfp4(weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """A 2D float weight -> (packed 4 bit codes, tiled fp8 block scales, fp32 tensor scale), the inverse of
    :func:`decode_nvfp4`. Rows and columns are padded with zeros to multiples of 16."""
    rows, columns = weight.shape
    up = lambda value: -(-value // _BLOCK) * _BLOCK  # noqa: E731
    padded = weight.new_zeros(up(rows), up(columns), dtype=torch.float32)
    padded[:rows, :columns] = weight.float()
    blocks = padded.reshape(padded.shape[0], -1, _BLOCK)
    tensor_scale = (padded.abs().amax() / (_FP4_MAX * _FP8_MAX)).clamp(min=1e-12)
    block_scales = (blocks.abs().amax(dim=-1) / _FP4_MAX / tensor_scale).clamp(max=_FP8_MAX).to(torch.float8_e4m3fn)
    divisor = (block_scales.float() * tensor_scale)[:, :, None]
    scaled = torch.where(divisor > 0, blocks / divisor.clamp(min=1e-30), torch.zeros_like(blocks))
    magnitudes = torch.tensor(_E2M1[:8], device=weight.device)
    codes = torch.bucketize(scaled.abs().clamp(max=_FP4_MAX), (magnitudes[1:] + magnitudes[:-1]) / 2)
    codes = (codes + 8 * (scaled < 0)).to(torch.uint8).reshape(padded.shape)
    packed = (codes[:, 0::2] << 4) | codes[:, 1::2]
    return packed, to_tiled(block_scales), tensor_scale.float()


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
                weight = f"{layer}.weight"
                if layer not in found and weight in self.keys:
                    kind = self.handle.get_slice(weight).get_dtype()
                    if kind in ("F8_E4M3", "F8_E5M2"):
                        found[layer] = {"format": "float8_e4m3fn" if kind == "F8_E4M3" else "float8_e5m2"}
        unknown = sorted({d.get("format") for d in found.values()} - set(SUPPORTED))
        if unknown:
            raise RuntimeError(f"{self.path.name}: quantization format {', '.join(map(str, unknown))} is not supported "
                               f"(supported: {', '.join(SUPPORTED)}).")
        return found

    def names(self) -> list[str]:
        side = {f"{layer}.{leaf}" for layer in self.formats for leaf in _SIDE
                if layer not in self.kept or leaf == "comfy_quant"}
        found = [k for k in self.ordered_keys if k not in side and not k.endswith("scaled_fp8")]
        # Formats without a literal ``.weight`` tensor expose ``<layer>.weight`` virtually so callers match.
        existing = set(found)
        for layer, desc in self.formats.items():
            if desc.get("format") in ("quip_e8p_2bit", "dyn_124_qtip") and layer not in self.kept:
                virtual = f"{layer}.weight"
                if virtual not in existing:
                    found.append(virtual)
                    existing.add(virtual)
        return found

    def layer_of(self, key: str) -> str | None:
        """The quantized layer ``key`` belongs to: ``<layer>.weight`` for linear layers, or the tensor itself for
        stacked weights stored under their own name (for example the experts of a mixture-of-experts block)."""
        if key.endswith(".weight") and key.removesuffix(".weight") in self.formats:
            return key.removesuffix(".weight")
        return key if key in self.formats else None

    def quantized(self, key: str) -> bool:
        return self.layer_of(key) is not None

    def _side(self, layer: str, leaf: str) -> Tensor | None:
        key = f"{layer}.{leaf}"
        return self.handle.get_tensor(key) if key in self.keys else None

    def tensor(self, key: str) -> Tensor:
        layer = self.layer_of(key)
        if layer is None or layer in self.kept:
            return self.handle.get_tensor(key)
        value = self.handle.get_tensor(key) if key in self.keys else None
        weight = self._expand(layer, value)
        smoothing = self._side(layer, "pre_quant_scale")
        # AWQ files scale the layer's input before the product: the same as scaling the columns of the weight
        return weight if smoothing is None else weight * smoothing.float()[None, :]

    def _expand(self, layer: str, value: Tensor | None) -> Tensor:
        description = self.formats[layer]
        kind, scale = description["format"], self._side(layer, "weight_scale")
        if kind in GROUPED_A8:
            return self._grouped_a8(layer, value, description)
        if kind in _EXTENDED_2BIT:
            return self._extended_2bit(layer, value, description)
        if kind in ("float8_e4m3fn", "float8_e5m2"):
            if scale is None:
                return value.float()
            if scale.ndim == 1 and value.ndim >= 2 and scale.numel() == value.shape[0]:
                scale = scale.reshape(-1, *([1] * (value.ndim - 1)))
            return value.float() * scale.float()
        if scale is None:
            raise RuntimeError(f"{self.path.name}: '{layer}' is {kind} but has no weight_scale.")
        if kind == "nvfp4":
            tensor_scale = self._side(layer, "weight_scale_2")
            if value.dim() == 3:  # an expert bank: every expert has its own block and tensor scales
                scales = tensor_scale.reshape(-1).expand(value.shape[0]) if tensor_scale.numel() == 1 else tensor_scale
                weight = torch.stack([decode_nvfp4(value[i], scale[i], scales[i]) for i in range(value.shape[0])])
            else:
                weight = decode_nvfp4(value, scale, tensor_scale)
            shape = description.get("orig_shape")  # written when padded to whole blocks: crop back
            if shape:
                weight = weight[..., : shape[-2], : shape[-1]]
            return weight
        settings = {**description.get("params", {}), **description}
        if kind == "convrot_w4a4":
            codes = torch.stack([value & 0x0F, (value >> 4) & 0x0F], dim=-1).reshape(*value.shape[:-1], -1).to(torch.int32)
            codes = torch.where(codes > 7, codes - 16, codes)  # signed nibbles, low one is the even column
            weight = codes.float() * scale.float().reshape(*value.shape[:-1], 1)
            return rotate_groups(weight, int(settings.get("convrot_groupsize", 256)))
        weight = value.float() * scale.float()
        return rotate_groups(weight, int(settings.get("convrot_groupsize", 256))) if settings.get("convrot") else weight

    def _grouped_a8(self, layer: str, value: Tensor, description: dict) -> Tensor:
        try:
            from comfy_kitchen.backends.eager.w4a8_int8 import dequantize_w4a8_int8_weight
        except Exception as exc:  # noqa: BLE001 - missing, or failing to start its GPU backends
            raise RuntimeError(f"{self.path.name}: '{layer}' is {description['format']}; reading it needs the optional "
                               "package comfy-kitchen (pip install comfy-kitchen).") from exc
        s_rel, s_channel = self._side(layer, "weight_s_rel"), self._side(layer, "weight_s_channel")
        codebook = self._side(layer, "weight_codebook")
        group = int(description.get("group_size", 16))
        rotation = int(description.get("convrot_groupsize", 256))

        def one(packed: Tensor, relative: Tensor, channel: Tensor) -> Tensor:
            return dequantize_w4a8_int8_weight(packed, relative, channel.float(), codebook, None, group, rotation,
                                               torch.float32)

        if value.dim() == 3:  # an expert bank stored [E, N, ...]: rows decode independently, so all in one call
            experts, rows = value.shape[:2]
            flat = one(value.reshape(experts * rows, -1), s_rel.reshape(experts * rows, -1), s_channel.reshape(-1))
            return flat.reshape(experts, rows, -1)
        return one(value, s_rel, s_channel)


    def _extended_2bit(self, layer: str, value: Tensor | None, description: dict) -> Tensor:
        from latentflow.engine.model_tools.grids import (
            ROTATION,
            decode_dyn_124_qtip,
            decode_qtip_tcq,
            decode_quip_e8p,
        )

        kind = description["format"]
        rot = int(description.get("convrot_groupsize", ROTATION))
        if kind == "quip_e8p_2bit":
            return decode_quip_e8p(
                self._side(layer, "weight_idx"),
                self._side(layer, "weight_signs"),
                self._side(layer, "weight_s_rel"),
                self._side(layer, "weight_s_channel"),
                self._side(layer, "weight_codebook_e8p"),
                group_size=int(description.get("group_size", 64)),
                rot=rot,
            )
        if kind == "qtip_tcq_2bit":
            return decode_qtip_tcq(
                value,
                self._side(layer, "weight_s_rel"),
                self._side(layer, "weight_s_channel"),
                self._side(layer, "weight_codebook_qtip"),
                group_size=int(description.get("group_size", 64)),
                rot=rot,
            )
        return decode_dyn_124_qtip(
            self._side(layer, "weight_t4"),
            self._side(layer, "weight_s_rel_t4"),
            self._side(layer, "weight_s_channel_t4"),
            self._side(layer, "weight_codebook_t4"),
            self._side(layer, "weight_t2"),
            self._side(layer, "weight_s_rel_t2"),
            self._side(layer, "weight_s_channel_t2"),
            self._side(layer, "weight_codebook_qtip"),
            self._side(layer, "weight_t1"),
            self._side(layer, "weight_s_rel_t1"),
            self._side(layer, "weight_s_channel_t1"),
            self._side(layer, "weight_tier_id"),
            self._side(layer, "weight_tier_slot"),
            description,
        )


class HeldWeight:
    """One quantized weight kept as stored (packed codes and their side tensors), expanded on demand. Holding a
    model this way takes its quantized size in memory; each weight is expanded only while its layer runs."""

    def __init__(self, file: ComfyFile, key: str) -> None:
        self.layer = file.layer_of(key)
        if self.layer is None:
            raise RuntimeError(f"{file.path.name}: {key} is not a quantized weight.")
        self.path = file.path  # read by the expansion code for its messages
        self.formats = {self.layer: file.formats[self.layer]}
        self.value = file.handle.get_tensor(key) if key in file.keys else None
        self.sides = {leaf: file._side(self.layer, leaf) for leaf in _SIDE if leaf != "comfy_quant"}

    def _side(self, layer: str, leaf: str) -> Tensor | None:
        return self.sides.get(leaf)

    _expand = ComfyFile._expand
    _grouped_a8 = ComfyFile._grouped_a8
    _extended_2bit = ComfyFile._extended_2bit

    def expand(self, experts: Tensor | None = None) -> Tensor:
        """The weight in float32, as ``ComfyFile.tensor`` returns it. ``experts``: for an expert bank, only these
        experts (in that order): a token routed to 8 of 256 experts needs 8 decoded, not the whole bank."""
        value, sides = self.value, self.sides
        if experts is not None and value is not None and value.dim() == 3:
            banks = value.shape[0]
            value = value[experts]
            sides = {leaf: (t[experts] if t is not None and t.dim() > 0 and t.shape[0] == banks and t.numel() > 1 else t)
                     for leaf, t in sides.items()}
        held, self.sides = self.sides, sides
        try:
            weight = self._expand(self.layer, value)
        finally:
            self.sides = held
        smoothing = sides.get("pre_quant_scale")
        return weight if smoothing is None else weight * smoothing.float()[None, :]
