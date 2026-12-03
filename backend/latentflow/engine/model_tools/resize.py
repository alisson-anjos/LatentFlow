"""Lowering the rank of an existing LoRA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from latentflow.core.cancel import check
from latentflow.engine.model_tools.extract import ExtractSettings, choose_rank
from latentflow.engine.model_tools.lora_file import read_lora


@dataclass
class Resize:
    layers: int
    rank_before: float
    rank_after: float
    kept_norm: float


def resize_lora(source: Path, target: Path, settings: ExtractSettings, device: torch.device | None = None,
                progress: Callable[[int, int], None] | None = None) -> Resize:
    """Exact singular values of ``up @ down`` (through two small QR decompositions), truncated as chosen."""
    from safetensors.torch import save_file

    if target.resolve() == source.resolve():
        raise RuntimeError("The output must not overwrite the input.")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layers = read_lora(source)
    out: dict[str, torch.Tensor] = {}
    before: list[int] = []
    after: list[int] = []
    kept = total = 0.0
    for index, (name, layer) in enumerate(layers.items(), start=1):
        check()
        left, core_left = torch.linalg.qr(layer.up.to(device) * layer.scale)
        right, core_right = torch.linalg.qr(layer.down.to(device).t())
        u, s, vh = torch.linalg.svd(core_left @ core_right.t())
        energy = float((s**2).sum())
        rank = choose_rank(s, energy, settings) if energy > 0 else 1
        root = s[:rank].sqrt()
        stem = f"diffusion_model.{name}"
        out[f"{stem}.lora_down.weight"] = (root[:, None] * (vh[:rank] @ right.t())).to(torch.bfloat16).cpu().contiguous()
        out[f"{stem}.lora_up.weight"] = ((left @ u[:, :rank]) * root[None]).to(torch.bfloat16).cpu().contiguous()
        out[f"{stem}.alpha"] = torch.tensor(float(rank))
        before.append(layer.rank)
        after.append(rank)
        kept += float((s[:rank] ** 2).sum())
        total += energy
        if progress:
            progress(index, len(layers))
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(target), metadata={"resized_by": "LatentFlow", "method": settings.method, "rank": str(settings.rank),
                                          "threshold": str(settings.threshold)})
    return Resize(len(layers), sum(before) / len(before), sum(after) / len(after), (kept / total) ** 0.5 if total else 1.0)
