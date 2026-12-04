"""Converting the weights of a model: ComfyUI int8 (ConvRot), nvfp4, fp8, or a different float precision."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor

from latentflow.core.cancel import check
from latentflow.engine.model_tools import hf_compressed
from latentflow.engine.model_tools.reader import DenseModel, plain_name
from latentflow.models.common.comfy_files import encode_nvfp4
from latentflow.models.common.convrot import rotate_groups

FORMATS = ("int8 ConvRot (ComfyUI)", "int8 (ComfyUI)", "nvfp4 (ComfyUI)", "fp8 e4m3", "bf16", "fp16")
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
    # the last dimension holds the input features for linear weights and for each matrix of a stacked weight
    group = _group_for(weight.shape[-1]) if rotate else 0
    work = rotate_groups(weight, group) if group else weight
    scale = work.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
    stored = (work / scale).round().clamp(-127, 127).to(torch.int8)
    back = stored.float() * scale
    return stored, scale, group, rotate_groups(back, group) if group else back


def _marker(description: dict) -> Tensor:
    return torch.frombuffer(bytearray(json.dumps(description).encode()), dtype=torch.uint8).clone()


def _nvfp4(layer: str, weight: Tensor, out: dict[str, Tensor], marker: dict) -> Tensor:
    """Store ``weight`` as ComfyUI nvfp4 in ``out``; returns the weight as read back. A stacked weight keeps its
    leading expert dimension, each expert with its own block and tensor scales, as ComfyUI's ``MoEExperts`` reads it."""
    from latentflow.models.common.comfy_files import decode_nvfp4

    matrices = [weight] if weight.dim() == 2 else list(weight)
    encoded = [encode_nvfp4(matrix) for matrix in matrices]
    rows, columns = weight.shape[-2:]
    back = torch.stack([decode_nvfp4(*parts)[:rows, :columns] for parts in encoded])
    packed, blocks, scale = (torch.stack(parts) for parts in zip(*encoded))
    if weight.dim() == 2:
        packed, blocks, scale, back = packed[0], blocks[0], scale[0], back[0]
    marker = {**marker, "format": "nvfp4"}
    if rows % 16 or columns % 16:
        marker["orig_shape"] = list(weight.shape)  # padded to whole blocks: the reader crops it back
    out[f"{layer}.weight"], out[f"{layer}.weight_scale"] = packed.cpu().contiguous(), blocks.cpu().contiguous()
    out[f"{layer}.weight_scale_2"], out[f"{layer}.comfy_quant"] = scale.cpu().contiguous(), _marker(marker)
    return back


def _quantizable(key: str, value: Tensor, patterns: list[re.Pattern]) -> bool:
    """Linear weights (``*.weight``, 2D) and stacked weights such as mixture-of-experts tensors (3D, any name)."""
    if not value.is_floating_point() or any(p.search(plain_name(key)) for p in patterns):
        return False
    if value.dim() == 2:
        return key.endswith(".weight") and min(value.shape) >= _MIN_SIDE
    # several stacked matrices only: (1, N, C) tensors are embeddings or tables, which stay in floating point
    return value.dim() == 3 and value.shape[0] > 1 and min(value.shape[-2:]) >= _MIN_SIDE


def _convert_tensors(model: DenseModel, format: str, patterns: list[re.Pattern], device: torch.device,
                     tick: Callable[[], None], hf_scheme: str | None = None,
                     ignored: list[str] | None = None) -> tuple[dict[str, Tensor], Conversion, list[float]]:
    """``hf_scheme`` set: write the compressed-tensors layout (linear weights only; small ones go to ``ignored``)."""
    out: dict[str, Tensor] = {}
    converted = kept = before = 0
    errors: list[float] = []
    for key in model.names():
        check()
        value = model.tensor(key, device)
        before += value.numel() * value.element_size()
        matrix = _quantizable(key, value, patterns)
        if hf_scheme is not None and format not in ("bf16", "fp16"):
            matrix = matrix and value.dim() == 2
            if not matrix and value.dim() == 2 and key.endswith(".weight") and value.is_floating_point() \
                    and min(value.shape) < _MIN_SIDE and not any(p.search(plain_name(key)) for p in patterns):
                ignored.append(key.removesuffix(".weight"))  # a small linear layer left in floating point
        if hf_scheme is not None and matrix and format not in ("bf16", "fp16"):
            dtype = value.dtype if value.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
            weight = value.float()
            back = hf_compressed.store(key.removesuffix(".weight"), weight, hf_scheme, out, dtype)
            errors.append(float((back - weight).norm() / weight.norm().clamp(min=1e-12)))
            converted += 1
        elif format in ("bf16", "fp16"):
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
            # ComfyUI names every quantized weight <layer>.weight: a stacked weight stored under its own name (as
            # Hugging Face stores experts) gets the suffix, and its marker the expert count ComfyUI's MoEExperts reads
            layer = key.removesuffix(".weight")
            marker = {"num_experts": weight.shape[0]} if weight.dim() == 3 else {}
            if format == "fp8 e4m3":
                stored = weight.to(torch.float8_e4m3fn)
                back = stored.float()
                out[f"{layer}.weight"] = stored.cpu().contiguous()
            elif format.startswith("nvfp4"):
                back = _nvfp4(layer, weight, out, marker)
            else:
                # one scale per output row ([E, out, 1] for stacked weights); ConvRot rotates the input features
                stored, scale, group, back = _int8(weight, "ConvRot" in format)
                marker = {**marker, "format": "int8_tensorwise", "convrot": bool(group)}
                if group:
                    marker["convrot_groupsize"] = group
                out[f"{layer}.weight"], out[f"{layer}.weight_scale"] = stored.cpu().contiguous(), scale.cpu().contiguous()
                out[f"{layer}.comfy_quant"] = _marker(marker)
            errors.append(float((back - weight).norm() / weight.norm().clamp(min=1e-12)))
            converted += 1
        del value
        tick()
    after = sum(t.numel() * t.element_size() for t in out.values())
    return out, Conversion(converted, kept, before, after, 0.0), errors


def _skip_words(skip: str, target: str) -> list[str]:
    words = [p.strip() for p in skip.split(",") if p.strip()]
    if target == hf_compressed.TARGET:
        words += [w for w in hf_compressed.ALWAYS_SKIP if w not in words]
    return words


def _prepare(format: str, skip: str, device: torch.device | None,
             target: str = hf_compressed.COMFY) -> tuple[list[re.Pattern], torch.device]:
    if format not in FORMATS:
        raise RuntimeError(f"Unknown format '{format}'; choose one of: {', '.join(FORMATS)}.")
    if target not in hf_compressed.TARGETS:
        raise RuntimeError(f"Unknown target '{target}'; choose one of: {', '.join(hf_compressed.TARGETS)}.")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return [re.compile(re.escape(p), re.IGNORECASE) for p in _skip_words(skip, target)], device


def convert_file(source: Path, target: Path, format: str, skip: str = DEFAULT_SKIP, device: torch.device | None = None,
                 progress: Callable[[int, int], None] | None = None) -> Conversion:
    """Write ``target`` with the matrices of ``source`` converted to ``format``; everything else is copied
    (floating point tensors follow the precision for bf16 / fp16)."""
    from safetensors.torch import save_file

    if target.resolve() == source.resolve():
        raise RuntimeError("The output must not overwrite the input.")
    patterns, device = _prepare(format, skip, device)
    with DenseModel(source) as model:
        total, done = len(model.names()), [0]

        def tick() -> None:
            done[0] += 1
            if progress:
                progress(done[0], total)

        out, result, errors = _convert_tensors(model, format, patterns, device, tick)
        metadata = {**model.metadata, "converted_by": "LatentFlow", "weight_format": format}
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(target), metadata=metadata)
    result.mean_error = sum(errors) / len(errors) if errors else 0.0
    return result


def convert_model(source, target: Path, format: str, skip: str = DEFAULT_SKIP, device: torch.device | None = None,
                  progress: Callable[[int, int], None] | None = None, layout: str = hf_compressed.COMFY) -> Conversion:
    """Convert a :class:`ModelSource`: a lone file goes to the ``target`` file; a sharded model goes to the ``target``
    folder shard by shard (only one shard is held in memory), with a new index and the configuration and tokenizer
    files copied beside it, so the folder loads as the same model."""
    from latentflow.engine.model_tools.sources import INDEX, SIDE_FILES

    hf_scheme = hf_compressed.scheme_for(format) if layout == hf_compressed.TARGET else None
    if not source.sharded:
        if hf_scheme is not None:
            raise RuntimeError(f"{hf_compressed.TARGET}: give the model folder or repository (with its config.json), "
                               "not a lone .safetensors file.")
        return convert_file(source.shards[0], target, format, skip, device, progress)
    from safetensors.torch import save_file

    if target.suffix.lower() == ".safetensors":
        raise RuntimeError("A sharded model is saved to a folder: give a folder path instead of a .safetensors file.")
    if target.resolve() == source.folder.resolve():
        raise RuntimeError("The output folder must not be the model's own folder.")
    patterns, device = _prepare(format, skip, device, layout)
    ignored: list[str] = []
    target.mkdir(parents=True, exist_ok=True)
    with_names = []
    for shard in source.shards:
        with DenseModel(shard) as model:
            with_names.append(len(model.names()))
    total, done = sum(with_names), [0]

    def tick() -> None:
        done[0] += 1
        if progress:
            progress(done[0], total)

    weight_map: dict[str, str] = {}
    sums = Conversion(0, 0, 0, 0, 0.0)
    errors: list[float] = []
    for shard in source.shards:
        with DenseModel(shard) as model:
            out, result, shard_errors = _convert_tensors(model, format, patterns, device, tick, hf_scheme, ignored)
            metadata = {**model.metadata, "converted_by": "LatentFlow", "weight_format": format}
            if hf_scheme is not None:
                metadata = {"format": "pt", **model.metadata}  # what transformers expects in a shard header
        save_file(out, str(target / shard.name), metadata=metadata)
        weight_map.update({key: shard.name for key in out})
        sums.converted, sums.kept = sums.converted + result.converted, sums.kept + result.kept
        sums.bytes_before, sums.bytes_after = sums.bytes_before + result.bytes_before, sums.bytes_after + result.bytes_after
        errors += shard_errors
        del out
    (target / INDEX).write_text(json.dumps({"metadata": {"total_size": sums.bytes_after, "weight_format": format},
                                            "weight_map": dict(sorted(weight_map.items()))}, indent=2))
    import shutil

    for pattern in SIDE_FILES:
        for file in source.folder.glob(pattern):
            if file.is_file() and file.name != INDEX and file.suffix not in (".safetensors", ".py"):
                destination = target / file.relative_to(source.folder)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file, destination)
    if hf_scheme is not None:
        hf_compressed.write_config(target, hf_scheme, _skip_words(skip, layout), ignored)
    sums.mean_error = sum(errors) / len(errors) if errors else 0.0
    return sums
