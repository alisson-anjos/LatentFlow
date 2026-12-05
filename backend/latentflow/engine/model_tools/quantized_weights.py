"""Loading a model folder that LatentFlow quantized (ComfyUI layout) back into a PyTorch model.

A converted folder keeps the configuration and tokenizer, so the model class is built as usual; its quantized
matrices are stored in packed form under other tensor names, so the loader leaves them unset and :func:`fill`
writes them expanded to the model's precision. Three name forms are matched:

* the parameter's own name (``layers.0.self_attn.q_proj.weight``);
* an expert bank written as ``<bank>.weight`` for ComfyUI's MoEExperts, loaded into the parameter ``<bank>``;
* one matrix per expert (``experts.<e>.gate_proj.weight`` ...) written for a model that fuses them into a bank.

Nothing here imports a model framework; the caller loads the model."""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from torch import nn

from latentflow.engine.model_tools.reader import DenseModel

_PER_EXPERT = re.compile(r"^(?P<bank>.*\.experts)\.(?P<expert>\d+)\.(?P<piece>gate_proj|up_proj|down_proj)\.weight$")


def _shards(folder: Path) -> list[Path]:
    return sorted(Path(folder).glob("*.safetensors"))


def is_quantized(folder: Path) -> bool:
    """True when a model folder holds layers written in ComfyUI's quantized layout."""
    folder = Path(folder)
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        names = json.loads(index.read_text()).get("weight_map", {})
        return any(name.endswith(".comfy_quant") for name in names)
    for shard in _shards(folder):
        with DenseModel(shard) as model:
            if model.markers:
                return True
    return False


def fill(model: nn.Module, folder: Path) -> int:
    """Write every quantized matrix of ``folder`` into ``model``, expanded; returns how many were written.
    Raises if one has no parameter to go to, so a model is never left with weights the loader made up."""
    params = dict(model.named_parameters())
    written, missing = 0, []
    for shard in _shards(folder):
        with DenseModel(shard) as source:
            for key in source.names():
                if not source.file.quantized(key):
                    continue
                if _write(params, key, lambda: source.tensor(key, torch.device("cpu"))):
                    written += 1
                else:
                    missing.append(key)
    if missing:
        raise RuntimeError(f"{len(missing)} quantized tensors of {folder} have no parameter in the model "
                           f"(for example {missing[0]}).")
    return written


def _write(params: dict[str, nn.Parameter], key: str, value) -> bool:
    name = key if key in params else key.removesuffix(".weight")
    if name in params:
        target = params[name]
        target.data.copy_(value().to(target.dtype).reshape(target.shape))
        return True
    match = _PER_EXPERT.match(key)
    if match is None:
        return False
    bank, expert = match["bank"], int(match["expert"])
    if match["piece"] == "down_proj":
        target = params.get(f"{bank}.down_proj")
        rows = slice(None)
    else:
        target = params.get(f"{bank}.gate_up_proj")
        if target is not None:
            half = target.shape[1] // 2
            rows = slice(0, half) if match["piece"] == "gate_proj" else slice(half, None)
    if target is None or target.dim() != 3:
        return False
    piece = target.data[expert, rows]
    piece.copy_(value().to(target.dtype).reshape(piece.shape))
    return True
