"""Writing quantized weights in the ``compressed-tensors`` layout that Hugging Face ``transformers`` and vLLM load.

Only ``nn.Linear`` weights are quantized in this layout (stacked expert tensors stay in floating point), and the
model folder's ``config.json`` gains a ``quantization_config`` that names the quantized layers' scheme and the layers
left in floating point. Supported: int8 per output channel (W8A16), fp8 e4m3 per channel (W8A16) and nvfp4 (4 bit
floats in groups of 16 with fp8 group scales and one global scale, W4A16). The values are the same as the ComfyUI
files; only the packing differs (low nibble first, plain row-major group scales, a reciprocal global scale)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from torch import Tensor

TARGET = "Hugging Face (compressed-tensors)"
COMFY = "ComfyUI / LatentFlow"
TARGETS = (COMFY, TARGET)
#: always kept in floating point here: embeddings are not linear layers, and the layout only quantizes linear layers
ALWAYS_SKIP = ("embed",)


#: format name -> compressed-tensors scheme for the formats added with calibration
_NEW_SCHEMES = {"W8A8 int": "w8a8", "W4A8 int": "w4a8", "W4A16 int": "w4a16"}
#: 4 bit integer weights are stored in groups of this many inputs
INT4_GROUP = 128


def scheme_for(format: str) -> str:
    if format in _NEW_SCHEMES:
        return _NEW_SCHEMES[format]
    if format.startswith("int8") and "ConvRot" not in format:
        return "int8"
    if format.startswith("nvfp4"):
        return "nvfp4"
    if format == "fp8 e4m3":
        return "fp8"
    if format in ("bf16", "fp16"):
        return "float"
    raise RuntimeError(f"{TARGET}: '{format}' has no equivalent in this layout (ConvRot and the 3, 5 and 6 bit "
                       "formats are ComfyUI only); choose W8A8 int, int8, W4A8 int, W4A16 int, nvfp4, fp8 e4m3, "
                       "bf16 or fp16.")


def store(layer: str, weight: Tensor, scheme: str, out: dict[str, Tensor], dtype: torch.dtype) -> Tensor:
    """Write ``layer``'s quantized tensors into ``out``; returns the weight as it reads back."""
    if scheme == "int8":
        scale = (weight.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-12)
        stored = (weight / scale).round().clamp(-128, 127).to(torch.int8)
        out[f"{layer}.weight"], out[f"{layer}.weight_scale"] = stored.cpu(), scale.to(dtype).cpu()
        return stored.float() * scale.to(dtype).float()
    if scheme == "fp8":
        scale = (weight.abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-12)
        stored = (weight / scale).to(torch.float8_e4m3fn)
        out[f"{layer}.weight"], out[f"{layer}.weight_scale"] = stored.cpu(), scale.to(dtype).cpu()
        return stored.float() * scale.to(dtype).float()
    from latentflow.models.common.comfy_files import decode_nvfp4, encode_nvfp4, from_tiled

    rows, columns = weight.shape
    if columns % 16:
        raise RuntimeError(f"{TARGET}: nvfp4 needs input features in multiples of 16 ({layer} has {columns}).")
    packed, tiled, tensor_scale = encode_nvfp4(weight)
    back = decode_nvfp4(packed, tiled, tensor_scale)[:rows, :columns]
    codes = torch.stack([packed >> 4, packed & 0x0F], dim=-1).reshape(packed.shape[0], -1)[:rows]
    out[f"{layer}.weight_packed"] = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).cpu()  # low nibble first
    out[f"{layer}.weight_scale"] = from_tiled(tiled, packed.shape[0], columns // 16)[:rows].contiguous().cpu()
    out[f"{layer}.weight_global_scale"] = (1.0 / tensor_scale).reshape(1).float().cpu()
    return back


def _weights_args(scheme: str) -> dict:
    if scheme in ("w4a8", "w4a16"):
        return {"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": INT4_GROUP,
                "dynamic": False}
    if scheme in ("int8", "w8a8"):
        return {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel", "dynamic": False}
    if scheme == "fp8":
        return {"num_bits": 8, "type": "float", "symmetric": True, "strategy": "channel", "dynamic": False}
    return {"num_bits": 4, "type": "float", "symmetric": True, "strategy": "tensor_group", "group_size": 16,
            "dynamic": False, "scale_dtype": "torch.float8_e4m3fn"}


_FORMATS = {"int8": "int-quantized", "fp8": "float-quantized", "nvfp4": "nvfp4-pack-quantized",
            "w8a8": "int-quantized", "w4a8": "pack-quantized", "w4a16": "pack-quantized"}
#: int8 activations quantized per token while the model runs
_DYNAMIC_INT8 = {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "token", "dynamic": True}


def write_config(folder: Path, scheme: str, skip_patterns: list[str], ignored: list[str]) -> None:
    """Add the ``quantization_config`` to ``folder/config.json`` (already copied from the source)."""
    if scheme == "float":
        return
    path = folder / "config.json"
    if not path.is_file():
        raise RuntimeError(f"{TARGET}: the model folder has no config.json to describe the quantization in.")
    config = json.loads(path.read_text())
    patterns = [f"re:(?i).*{re.escape(p)}.*" for p in skip_patterns]
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": _FORMATS[scheme],
        "quantization_status": "compressed",
        "config_groups": {"group_0": {"targets": ["Linear"], "weights": _weights_args(scheme),
                                      "input_activations": _DYNAMIC_INT8 if scheme in ("w8a8", "w4a8") else None,
                                      "output_activations": None, "format": _FORMATS[scheme]}},
        "ignore": patterns + sorted(ignored),
        "kv_cache_scheme": None,
    }
    path.write_text(json.dumps(config, indent=2) + "\n")
