"""Writing a LoRA into the weights of its base model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from latentflow.core.cancel import check
from latentflow.engine.model_tools.lora_file import read_lora
from latentflow.engine.model_tools.reader import DenseModel, plain_name


@dataclass
class Merge:
    layers: int
    copied: int


def merge_lora(base: Path, lora: Path, target: Path, strength: float = 1.0, device: torch.device | None = None,
               progress: Callable[[int, int], None] | None = None) -> Merge:
    """``target`` = ``base`` with ``strength`` times the LoRA added. Layers stored as int8 come out as bf16."""
    from safetensors.torch import save_file

    if target.resolve() in (base.resolve(), lora.resolve()):
        raise RuntimeError("The output must not overwrite an input.")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pending = read_lora(lora)
    total = len(pending)
    out: dict[str, torch.Tensor] = {}
    with DenseModel(base) as model:
        names = model.names()
        for index, key in enumerate(names, start=1):
            check()
            value = model.tensor(key, device)
            name = plain_name(key).removesuffix(".weight")
            layer = pending.pop(name, None) if key.endswith(".weight") else None
            if layer is not None:
                delta = layer.up.to(device) @ layer.down.to(device) * (layer.scale * strength)
                if delta.shape != value.shape:
                    raise RuntimeError(f"LoRA layer '{name}' is {tuple(delta.shape)} but the model has {tuple(value.shape)}: wrong base model.")
                dtype = value.dtype if value.is_floating_point() and key.removesuffix(".weight") not in model.markers else torch.bfloat16
                value = (value.float() + delta).to(dtype)
            elif key.removesuffix(".weight") in model.markers and key.endswith(".weight"):
                value = value.to(torch.bfloat16)
            out[key] = value.cpu().contiguous()
            if progress:
                progress(index, len(names))
        metadata = {**model.metadata, "merged_by": "LatentFlow", "merged_lora": lora.name, "merged_strength": str(strength)}
    if pending:
        raise RuntimeError(f"{len(pending)} of {total} LoRA layers are not in this model (first: {next(iter(pending))}): wrong base model.")
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(target), metadata=metadata)
    return Merge(total, len(out) - total)
