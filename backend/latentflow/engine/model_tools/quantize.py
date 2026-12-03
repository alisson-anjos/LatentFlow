"""Converting the weights of a model file: ComfyUI int8 (ConvRot), fp8, or a different float precision."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor

from latentflow.core.cancel import check
from latentflow.engine.model_tools.reader import DenseModel, plain_name
from latentflow.models.common.convrot import rotate_groups

FORMATS = ("int8 ConvRot (ComfyUI)", "int8 (ComfyUI)", "fp8 e4m3", "bf16", "fp16")
#: layers that are small or sensitive and normally stay in floating point
DEFAULT_SKIP = "norm, embed, patch, modulation, adaln, time_in, img_in, txt_in, final_layer, proj_out"
_MIN_SIDE = 64


@dataclass
class Conversion:
    converted: int
    kept: int
    bytes_before: int
    bytes_after: int
    mean_error: float  # relative error of the converted weights


def _group_for(inputs: int) -> int:
    return next((size for size in (256, 64, 16, 4) if inputs % size == 0), 0)


def _int8(weight: Tensor, rotate: bool) -> tuple[Tensor, Tensor, int, Tensor]:
    group = _group_for(weight.shape[1]) if rotate else 0
    work = rotate_groups(weight, group) if group else weight
    scale = work.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
    stored = (work / scale).round().clamp(-127, 127).to(torch.int8)
    back = stored.float() * scale
    return stored, scale, group, rotate_groups(back, group) if group else back


def convert_file(source: Path, target: Path, format: str, skip: str = DEFAULT_SKIP, device: torch.device | None = None,
                 progress: Callable[[int, int], None] | None = None) -> Conversion:
    """Write ``target`` with the matrices of ``source`` converted to ``format``; everything else is copied
    (floating point tensors follow the precision for bf16 / fp16)."""
    from safetensors.torch import save_file

    if format not in FORMATS:
        raise RuntimeError(f"Unknown format '{format}'; choose one of: {', '.join(FORMATS)}.")
    if target.resolve() == source.resolve():
        raise RuntimeError("The output must not overwrite the input.")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    patterns = [re.compile(re.escape(p.strip()), re.IGNORECASE) for p in skip.split(",") if p.strip()]
    out: dict[str, Tensor] = {}
    converted = kept = before = after = 0
    errors: list[float] = []
    with DenseModel(source) as model:
        names = model.names()
        for index, key in enumerate(names, start=1):
            check()
            value = model.tensor(key, device)
            before += value.numel() * value.element_size()
            matrix = (key.endswith(".weight") and value.dim() == 2 and min(value.shape) >= _MIN_SIDE and value.is_floating_point()
                      and not any(p.search(plain_name(key)) for p in patterns))
            if format in ("bf16", "fp16"):
                dtype = torch.bfloat16 if format == "bf16" else torch.float16
                if value.is_floating_point():
                    if matrix:
                        errors.append(float((value.to(dtype).float() - value.float()).norm() / value.float().norm().clamp(min=1e-12)))
                    value, converted = value.to(dtype), converted + 1
                else:
                    kept += 1
                out[key] = value.cpu().contiguous()
            elif not matrix:
                out[key], kept = value.cpu().contiguous(), kept + 1
            else:
                weight = value.float()
                if format == "fp8 e4m3":
                    stored = weight.to(torch.float8_e4m3fn)
                    back = stored.float()
                    out[key] = stored.cpu().contiguous()
                else:
                    stored, scale, group, back = _int8(weight, "ConvRot" in format)
                    layer = key.removesuffix(".weight")
                    marker = {"format": "int8_tensorwise", "convrot": bool(group)}
                    if group:
                        marker["convrot_groupsize"] = group
                    out[key], out[f"{layer}.weight_scale"] = stored.cpu().contiguous(), scale.cpu().contiguous()
                    out[f"{layer}.comfy_quant"] = torch.frombuffer(bytearray(json.dumps(marker).encode()), dtype=torch.uint8).clone()
                errors.append(float((back - weight).norm() / weight.norm().clamp(min=1e-12)))
                converted += 1
            if progress:
                progress(index, len(names))
        metadata = {**model.metadata, "converted_by": "LatentFlow", "weight_format": format}
    after = sum(t.numel() * t.element_size() for t in out.values())
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(target), metadata=metadata)
    return Conversion(converted, kept, before, after, sum(errors) / len(errors) if errors else 0.0)
