"""Converting the weights of a model: integer W·A formats (W8A8 down to W3A8, W4A4, W4A16), nvfp4, fp8, or a
different float precision, for ComfyUI or for Hugging Face (compressed-tensors).

Weights are rounded to the nearest representable value, or calibrated with GPTQ on sample text when the model is
one ``transformers`` can run (see :mod:`calibration`). The formats that existed before calibration keep their
original round-to-nearest code, so files converted before are reproduced byte for byte."""

from __future__ import annotations

import gc
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor

from latentflow.core.cancel import check
from latentflow.engine.model_tools import hf_compressed
from latentflow.engine.model_tools.grids import Grid, Stored
from latentflow.engine.model_tools.reader import DenseModel, plain_name
from latentflow.models.common.comfy_files import encode_nvfp4
from latentflow.models.common.convrot import rotate_groups

_ORIGINAL_FORMATS = ("int8 ConvRot (ComfyUI)", "int8 (ComfyUI)", "nvfp4 (ComfyUI)", "fp8 e4m3", "bf16", "fp16")
#: integer weights / activations; W·A8 with 3 to 6 bit codes and W4A4 are ComfyUI layouts, W4A16 a Hugging Face one
GRID_FORMATS = ("W8A8 int", "W6A8 int", "W5A8 int", "W4A8 int", "W3A8 int", "W4A4 int ConvRot", "W4A16 int", "QuIP# E8P 2-bit", "QTIP TCQ 2-bit", "Dynamic {1,2,4}-bit QTIP")
FORMATS = _ORIGINAL_FORMATS + GRID_FORMATS
ROUNDINGS = ("Round to nearest", "GPTQ (calibrated)")
#: what happens to embedding tables (token embeddings, n-gram tables): looked up a few rows at a time, never
#: multiplied, so int8 with one scale per row keeps them almost exactly (cosine 0.99998 on Qwen4's n-gram table)
TABLES = ("Keep in float", "int8 per row")
_TABLE_MIN = 1 << 24  # elements: smaller tables (position embeddings...) are not worth it
#: layers that are small or sensitive and normally stay in floating point (routers and mixers of language models too)
DEFAULT_SKIP = ("norm, embed, patch, modulation, adaln, time_in, img_in, txt_in, final_layer, final_linear, "
                "proj_out, lm_head, mlp.gate., router, shared_expert_gate, hyper_connection, mhc_, linear_g")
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


def make_grid(format: str, target: str, weight: Tensor) -> Grid | None:
    """The grid ``format`` stores ``weight`` with (a stacked weight as one [E·N, K] matrix), or None when the
    weight stays in floating point. Weights whose shape the format cannot hold fall back to int8."""
    from latentflow.engine.model_tools import grids

    stacked = weight.dim() == 3
    columns = weight.shape[-1]
    if target == hf_compressed.TARGET:
        if stacked:
            return None  # compressed-tensors quantizes linear layers only
        scheme = hf_compressed.scheme_for(format)
        dtype = weight.dtype if weight.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        grid = {"int8": lambda: grids.HfInt(8, 0, dtype), "w8a8": lambda: grids.HfInt(8, 0, dtype),
                "w4a8": lambda: grids.HfInt(4, hf_compressed.INT4_GROUP, dtype),
                "w4a16": lambda: grids.HfInt(4, hf_compressed.INT4_GROUP, dtype),
                "fp8": lambda: grids.Fp8Grid(True, dtype), "nvfp4": lambda: grids.Nvfp4Grid("hf")}.get(scheme)
        grid = grid() if grid else None
        return grid if grid is not None and grid.fits(weight) else None
    if format == "W4A16 int":
        raise RuntimeError("W4A16 int is a Hugging Face (compressed-tensors) format; for ComfyUI choose W4A8 int.")
    if format in ("int8 ConvRot (ComfyUI)", "W8A8 int"):
        grid = grids.ComfyInt8(True)
    elif format == "int8 (ComfyUI)":
        grid = grids.ComfyInt8(False)
    elif format.startswith("nvfp4"):
        grid = grids.Nvfp4Grid("comfy")
        if stacked and weight.shape[1] % 128:
            return grids.ComfyInt8(columns % grids.ROTATION == 0)  # per-expert block scale tiles need whole tiles
    elif format == "fp8 e4m3":
        grid = grids.Fp8Grid(False)
    elif format == "W4A4 int ConvRot":
        # ComfyUI's expert banks read the grouped W·A8 layouts, not W4A4: banks keep 4 bit weights that way
        grid = grids.ComfyGroupedA8(4) if stacked else grids.ComfyW4A4()
    elif format == "QuIP# E8P 2-bit":
        # Hybrid SOTA: 3D MoE expert banks in 2.125 bpw 8D lattice; 2D dense/attention/audio stay lossless W4A8
        grid = grids.ComfyQuipE8P() if stacked else grids.ComfyGroupedA8(4)
    elif format == "QTIP TCQ 2-bit":
        # Hybrid SOTA: 3D MoE expert banks in 2.125 bpw bitshift trellis TCQ; 2D dense/attention/audio stay lossless W4A8
        grid = grids.ComfyQtipTcq() if stacked else grids.ComfyGroupedA8(4)
    elif format == "Dynamic {1,2,4}-bit QTIP":
        # Hybrid 2026 SOTA: 3D MoE expert banks in router-energy Dynamic {1,2,4}-bit (~2.126 bpw); dense/attn/audio stay W4A8
        grid = grids.ComfyDynamic124Qtip() if stacked else grids.ComfyGroupedA8(4)
    else:
        grid = grids.ComfyGroupedA8(int(format[1]))
    return grid if grid.fits(weight) else grids.ComfyInt8(columns % grids.ROTATION == 0)


def apply_grid(weight: Tensor, grid: Grid, chosen: Tensor | None = None) -> tuple[Stored, Tensor]:
    """Fit ``grid`` on ``weight`` ([N, K] or a stack [E, N, K]) and store ``chosen`` (values already on the grid, in
    its basis), or the nearest values when not given. Returns what to write and the weight as it reads back."""
    from latentflow.models.common.convrot import rotate_groups

    stacked = weight.dim() == 3
    columns = weight.shape[-1]
    basis = rotate_groups(weight.float(), grid.rotation) if grid.rotation else weight.float()
    flat = basis.reshape(-1, columns)
    grid.fit(flat)
    if chosen is None:
        chosen = grid.round(flat, torch.arange(columns, device=flat.device))
    chosen = chosen.reshape(-1, columns)
    stored = grid.store(chosen)
    if stacked:
        experts, rows = weight.shape[0], weight.shape[1]
        stored.tensors = {key: value.reshape(experts, rows, *value.shape[1:])
                          if value.dim() >= 1 and value.shape[0] == experts * rows else value
                          for key, value in stored.tensors.items()}
        if stored.description:
            stored.description = {**stored.description, "num_experts": experts}
    back = chosen.reshape(basis.shape)
    return stored, rotate_groups(back, grid.rotation) if grid.rotation else back


def _write(layer: str, stored: Stored, out: dict[str, Tensor]) -> None:
    for suffix, value in stored.tensors.items():
        out[f"{layer}.{suffix}"] = value.cpu().contiguous()
    if stored.description:
        out[f"{layer}.comfy_quant"] = _marker(stored.description)


def _table(key: str, value: Tensor) -> bool:
    """A large embedding table: a 2D floating tensor named like one (``embed_tokens``, ``*_embedding``)."""
    name = plain_name(key)
    return (value.dim() == 2 and value.is_floating_point() and value.numel() >= _TABLE_MIN and key.endswith(".weight")
            and ("embed_tokens" in name or "embedding" in name))


def _quantizable(key: str, value: Tensor, patterns: list[re.Pattern]) -> bool:
    """Linear weights (``*.weight``, 2D) and stacked weights such as mixture-of-experts tensors (3D, any name)."""
    if not value.is_floating_point() or any(p.search(plain_name(key)) for p in patterns):
        return False
    if value.dim() == 2:
        return key.endswith(".weight") and min(value.shape) >= _MIN_SIDE
    # several stacked matrices only: (1, N, C) tensors are embeddings or tables, which stay in floating point
    return value.dim() == 3 and value.shape[0] > 1 and min(value.shape[-2:]) >= _MIN_SIDE


def _load_hessian_for_key(key: str, hessian_dir: Path | None) -> Tensor | None:
    if hessian_dir is None or not hessian_dir.is_dir():
        return None
    m = re.search(r"layers\.(\d+)\.", key)
    if not m:
        return None
    li = int(m.group(1))
    path = hessian_dir / f"layer_{li:02d}.safetensors"
    if not path.is_file():
        return None
    from safetensors import safe_open

    target = "H_gu" if "W_gate_up" in key else ("H_dn" if "W_down" in key else None)
    if target is None:
        return None
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if target in f.keys():
            return f.get_tensor(target)
    return None


def _load_expert_probs_for_key(key: str, hessian_dir: Path | None) -> Tensor | None:
    if hessian_dir is None or not hessian_dir.is_dir():
        return None
    m = re.search(r"layers\.(\d+)\.", key)
    if not m:
        return None
    li = int(m.group(1))
    path = hessian_dir / f"layer_{li:02d}.safetensors"
    if not path.is_file():
        return None
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = f.keys()
        if "expert_probs" in keys:
            return f.get_tensor("expert_probs")
        if "expert_hits" in keys:
            return f.get_tensor("expert_hits").float()
    return None


def _convert_tensors(model: DenseModel, format: str, patterns: list[re.Pattern], device: torch.device,
                     tick: Callable[[], None], hf_scheme: str | None = None,
                     ignored: list[str] | None = None,
                     calibrated: dict | None = None,
                     tables: str = TABLES[0],
                     hessian_dir: Path | None = None) -> tuple[dict[str, Tensor], Conversion, list[float]]:
    """``hf_scheme`` set: write the compressed-tensors layout (linear weights only; small ones go to ``ignored``).
    ``calibrated``: checkpoint key -> :class:`~calibration.Calibrated` weights GPTQ already chose.
    ``tables``: :data:`TABLES`; int8 tables are written whatever the skip list says (ComfyUI layout only)."""
    out: dict[str, Tensor] = {}
    converted = kept = before = 0
    errors: list[float] = []
    target = hf_compressed.TARGET if hf_scheme is not None else hf_compressed.COMFY
    for key in model.names():
        check()
        # Keep the raw tensor on CPU first so skipped FP32 tensors and huge MoE banks never OOM VRAM
        value = model.file.tensor(key)
        nbytes = value.numel() * value.element_size()
        before += nbytes
        matrix = _quantizable(key, value, patterns)
        if tables == TABLES[1] and hf_scheme is None and _table(key, value):
            weight = value.to(device).float()
            stored, scale, _group, back = _int8(weight, False)  # one scale per row: a row is what a lookup reads
            layer = key.removesuffix(".weight")
            out[f"{layer}.weight"], out[f"{layer}.weight_scale"] = stored.cpu().contiguous(), scale.cpu().contiguous()
            out[f"{layer}.comfy_quant"] = _marker({"format": "int8_tensorwise", "convrot": False})
            errors.append(float((back - weight).norm() / weight.norm().clamp(min=1e-12)))
            converted += 1
            del value, weight, back
            tick()
            continue
        if calibrated and key in calibrated:
            _write(key.removesuffix(".weight"), calibrated[key].stored, out)
            errors.append(calibrated[key].error)
            converted += 1
            del value
            tick()
            continue
        if format in GRID_FORMATS and format not in ("bf16", "fp16"):
            grid = make_grid(format, target, value) if matrix else None
            if grid is None:
                if hf_scheme is not None and value.dim() == 2 and key.endswith(".weight") and value.is_floating_point() \
                        and not any(p.search(plain_name(key)) for p in patterns):
                    ignored.append(key.removesuffix(".weight"))  # a linear layer left in floating point
                out[key], kept = value.cpu().contiguous(), kept + 1
            else:
                from latentflow.engine.model_tools import grids

                if isinstance(grid, grids.ComfyGroupedA8):
                    stored, err = grid.quantize_chunked(value, device)
                elif isinstance(grid, grids.ComfyDynamic124Qtip):
                    hess = _load_hessian_for_key(key, hessian_dir)
                    ep = _load_expert_probs_for_key(key, hessian_dir)
                    stored, err = grid.quantize_chunked(value, device, hessians=hess, expert_probs=ep)
                    del hess, ep
                elif isinstance(grid, (grids.ComfyQuipE8P, grids.ComfyQtipTcq)):
                    hess = _load_hessian_for_key(key, hessian_dir)
                    stored, err = grid.quantize_chunked(value, device, hessians=hess)
                    del hess
                else:
                    w = value.to(device)
                    stored, back = apply_grid(w, grid)
                    err = float((back - w.float()).norm() / w.float().norm().clamp(min=1e-12))
                    del w, back
                _write(key.removesuffix(".weight"), stored, out)
                errors.append(err)
                converted += 1
                del stored
            if device.type == "cuda" and nbytes > (100 << 20):
                torch.cuda.empty_cache()
            del value
            tick()
            continue
        if hf_scheme is not None and format not in ("bf16", "fp16"):
            matrix = matrix and value.dim() == 2
            if not matrix and value.dim() == 2 and key.endswith(".weight") and value.is_floating_point() \
                    and min(value.shape) < _MIN_SIDE and not any(p.search(plain_name(key)) for p in patterns):
                ignored.append(key.removesuffix(".weight"))  # a small linear layer left in floating point
        if hf_scheme is not None and matrix and format not in ("bf16", "fp16"):
            dtype = value.dtype if value.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
            weight = value.to(device).float()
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
            weight = value.to(device).float()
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
        if device.type == "cuda" and nbytes > (100 << 20):
            torch.cuda.empty_cache()
        del value
        tick()
    after = sum(t.numel() * t.element_size() for t in out.values())
    return out, Conversion(converted, kept, before, after, 0.0), errors


def _signature(format: str, rounding: str, calibration, tables: str) -> dict[str, str]:
    """What a converted file says about how it was made."""
    from latentflow import __version__

    signed = {"converted_by": "LatentFlow", "latentflow_version": __version__,
              "latentflow_url": "https://github.com/alisson-anjos/LatentFlow", "weight_format": format,
              "rounding": rounding}
    if rounding != ROUNDINGS[0] and calibration is not None:
        signed["calibration"] = (f"{calibration.samples} samples x {calibration.tokens} tokens"
                                 f" ({calibration.data})")
    if tables != TABLES[0]:
        signed["embedding_tables"] = tables
    return signed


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
    if target == hf_compressed.COMFY and format == "W4A16 int":
        raise RuntimeError("W4A16 int is a Hugging Face (compressed-tensors) format; for ComfyUI choose W4A8 int.")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return [re.compile(re.escape(p), re.IGNORECASE) for p in _skip_words(skip, target)], device


def convert_file(source: Path, target: Path, format: str, skip: str = DEFAULT_SKIP, device: torch.device | None = None,
                 progress: Callable[[int, int], None] | None = None, rounding: str = ROUNDINGS[0],
                 tables: str = TABLES[0], hessian_dir: Path | None = None) -> Conversion:
    """Write ``target`` with the matrices of ``source`` converted to ``format``; everything else is copied
    (floating point tensors follow the precision for bf16 / fp16)."""
    from safetensors.torch import save_file

    if rounding != ROUNDINGS[0]:
        raise RuntimeError("GPTQ runs the model on sample text: give the model folder or repository (with its "
                           "config.json and tokenizer), not a lone .safetensors file.")

    if target.resolve() == source.resolve():
        raise RuntimeError("The output must not overwrite the input.")
    patterns, device = _prepare(format, skip, device)
    with DenseModel(source) as model:
        total, done = len(model.names()), [0]

        def tick() -> None:
            done[0] += 1
            if progress:
                progress(done[0], total)

        out, result, errors = _convert_tensors(model, format, patterns, device, tick, tables=tables, hessian_dir=hessian_dir)
        metadata = {**model.metadata, **_signature(format, rounding, None, tables)}
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(target), metadata=metadata)
    result.mean_error = sum(errors) / len(errors) if errors else 0.0
    return result


def convert_model(source, target: Path, format: str, skip: str = DEFAULT_SKIP, device: torch.device | None = None,
                  progress: Callable[[int, int], None] | None = None, layout: str = hf_compressed.COMFY,
                  rounding: str = ROUNDINGS[0], calibration=None,
                  note: Callable[[str], None] | None = None, tables: str = TABLES[0],
                  hessian_dir: Path | None = None) -> Conversion:
    """Convert a :class:`ModelSource`: a lone file goes to the ``target`` file; a sharded model goes to the ``target``
    folder shard by shard (only one shard is held in memory), with a new index and the configuration and tokenizer
    files copied beside it, so the folder loads as the same model.

    ``rounding`` GPTQ first calibrates the transformer blocks on sample text (``calibration``: a
    :class:`~calibration.CalibrationSettings`); everything it does not reach is rounded to nearest as usual."""
    from latentflow.engine.model_tools.sources import INDEX, SIDE_FILES

    hf_scheme = hf_compressed.scheme_for(format) if layout == hf_compressed.TARGET else None
    if rounding not in ROUNDINGS:
        raise RuntimeError(f"Unknown rounding '{rounding}'; choose one of: {', '.join(ROUNDINGS)}.")
    if rounding != ROUNDINGS[0] and format in ("bf16", "fp16"):
        raise RuntimeError(f"{format} is not quantized, so there is nothing for GPTQ to calibrate.")
    if not source.sharded:
        if hf_scheme is not None:
            raise RuntimeError(f"{hf_compressed.TARGET}: give the model folder or repository (with its config.json), "
                               "not a lone .safetensors file.")
        return convert_file(source.shards[0], target, format, skip, device, progress, rounding, tables, hessian_dir=hessian_dir)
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

    calibrated = None
    if rounding != ROUNDINGS[0]:
        # one bar for the whole conversion: calibration is most of the time, writing the shards the rest
        share = _CALIBRATION_SHARE
        calibrated = _calibrate(source, format, layout, patterns, device,
                                (lambda d, t: progress(int(share * d / max(1, t)), 1000)) if progress else None,
                                calibration, note)

        def tick() -> None:
            done[0] += 1
            if progress:
                progress(share + int((1000 - share) * done[0] / max(1, total)), 1000)
    weight_map: dict[str, str] = {}
    sums = Conversion(0, 0, 0, 0, 0.0)
    errors: list[float] = []
    for shard in source.shards:
        with DenseModel(shard) as model:
            out, result, shard_errors = _convert_tensors(model, format, patterns, device, tick, hf_scheme, ignored,
                                                         calibrated, tables, hessian_dir=hessian_dir)
            metadata = {**model.metadata, **_signature(format, rounding, calibration, tables)}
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


_CALIBRATION_SHARE = 800  # of 1000 progress steps


def _calibrate(source, format: str, layout: str, patterns: list[re.Pattern], device: torch.device,
               progress: Callable[[int, int], None] | None, settings, note=None) -> dict:
    """GPTQ the model's transformer blocks; returns checkpoint key -> calibrated weight."""
    from latentflow.engine.model_tools.calibration import CalibrationSettings, calibrate

    def grid_for(name: str, weight: Tensor) -> Grid | None:
        return make_grid(format, layout, weight) if _quantizable(name, weight, patterns) else None

    try:
        results = calibrate(source.folder, grid_for, settings or CalibrationSettings(), device, progress, note=note)
    finally:  # the model, its activations and Hessians are gone: give their GPU memory back to other runs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    from safetensors import safe_open

    keys: dict[str, tuple] = {}
    for shard in source.shards:
        with safe_open(str(shard), framework="pt") as handle:
            for key in handle.keys():
                keys[key] = tuple(handle.get_slice(key).get_shape())
    return match_names(results, keys)


def match_names(results: dict, keys: dict[str, tuple | None]) -> dict:
    """Checkpoint key -> calibrated weight. Parameter names usually equal checkpoint keys; when a loader adds or
    drops a prefix, the longest dotted suffix shared by exactly one key decides. A weight whose stored shape differs
    from the parameter (fused or transposed at load) is left to plain rounding."""
    by_suffix: dict[str, list[str]] = {}
    for key in keys:
        parts = key.split(".")
        for start in range(len(parts)):
            by_suffix.setdefault(".".join(parts[start:]), []).append(key)
    def find(name: str) -> str | None:
        if name in keys:
            return name
        parts = name.split(".")
        for start in range(1, len(parts) - 1):
            candidates = by_suffix.get(".".join(parts[start:]), [])
            if len(candidates) == 1:
                return candidates[0]
        return None

    matched = {}
    for name, value in results.items():
        key = find(name)
        if key is not None and (keys.get(key) is None or not value.shape or tuple(keys[key]) == tuple(value.shape)):
            matched[key] = value
            continue
        # an expert bank the checkpoint stores one matrix per expert (experts.<e>.gate_proj / up_proj / down_proj)
        matched.update(_per_expert(name, value, find, keys))
    return matched


def _per_expert(name: str, value, find, keys: dict) -> dict:
    """Split a calibrated [E, N, K] bank into the per-expert checkpoint tensors it was loaded from. Only layouts whose
    tensors are stored row by row can be split; anything else is left to plain rounding."""
    from latentflow.engine.model_tools.calibration import Calibrated

    if len(value.shape) != 3 or not name.endswith(("experts.gate_up_proj", "experts.down_proj")):
        return {}
    experts, rows = value.shape[0], value.shape[1]
    prefix = name.rsplit(".", 1)[0]
    pieces = [("gate_proj", 0, rows // 2), ("up_proj", rows // 2, rows)] if name.endswith("gate_up_proj") \
        else [("down_proj", 0, rows)]
    tensors, description = value.stored.tensors, dict(value.stored.description)
    if description.get("format") == "nvfp4" or "weight_packed" in tensors:
        return {}  # block scales are tiled across rows
    description.pop("num_experts", None)
    found = {}
    for expert in range(experts):
        for piece, start, end in pieces:
            key = find(f"{prefix}.{expert}.{piece}.weight")
            if key is None or (keys.get(key) is not None and tuple(keys[key]) != (end - start, value.shape[2])):
                return {}  # not the per-expert layout this bank was loaded from
            part = {suffix: (t[expert, start:end].contiguous() if t.dim() >= 2 and t.shape[0] == experts else t.clone())
                    for suffix, t in tensors.items()}
            found[key] = Calibrated(Stored(part, description), value.error, (end - start, value.shape[2]))
    return found
