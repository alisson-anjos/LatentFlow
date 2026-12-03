"""A LoRA from two models: the difference of every matrix, reduced to a low rank with a singular value
decomposition and written with ComfyUI key names."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor

from latentflow.core.cancel import check
from latentflow.engine.model_tools.reader import DenseModel, plain_name

METHODS = ("fixed rank", "frobenius norm kept", "singular value ratio")


@dataclass
class ExtractSettings:
    method: str = "fixed rank"
    rank: int = 32  # the rank, or the largest rank for the adaptive methods
    threshold: float = 0.9  # share of the Frobenius norm to keep, or smallest singular value relative to the largest
    minimum_change: float = 1e-4  # layers whose relative change is below this are left out


@dataclass
class Extraction:
    layers: int
    skipped: int
    mean_rank: float
    kept_norm: float  # share of the Frobenius norm of the differences the LoRA reproduces
    unmatched: int


def choose_rank(values: Tensor, total_energy: float, settings: ExtractSettings) -> int:
    """``values``: singular values, largest first; ``total_energy``: squared Frobenius norm of the matrix."""
    limit = min(settings.rank, values.numel())
    if settings.method == "fixed rank":
        return limit
    if settings.method == "frobenius norm kept":
        reached = torch.cumsum(values[:limit] ** 2, 0) >= settings.threshold**2 * total_energy
        return int(torch.nonzero(reached)[0]) + 1 if bool(reached.any()) else limit
    if settings.method == "singular value ratio":
        return max(1, int((values[:limit] >= settings.threshold * values[0]).sum()))
    raise RuntimeError(f"Unknown method '{settings.method}'; choose one of: {', '.join(METHODS)}.")


def extract_lora(base: Path, tuned: Path, target: Path, settings: ExtractSettings, device: torch.device | None = None,
                 progress: Callable[[int, int], None] | None = None) -> Extraction:
    from safetensors.torch import save_file

    if target.resolve() in (base.resolve(), tuned.resolve()):
        raise RuntimeError("The output must not overwrite an input.")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out: dict[str, Tensor] = {}
    ranks: list[int] = []
    skipped = 0
    kept_energy = total_energy = 0.0
    with DenseModel(base) as first, DenseModel(tuned) as second:
        others = {plain_name(k): k for k in second.names()}
        names = [k for k in first.names() if k.endswith(".weight")]
        unmatched = 0
        for index, key in enumerate(names, start=1):
            check()
            if progress:
                progress(index, len(names))
            name = plain_name(key)
            if name not in others:
                unmatched += 1
                continue
            original = first.tensor(key, device)
            changed = second.tensor(others[name], device)
            if original.dim() != 2 or original.shape != changed.shape or not original.is_floating_point():
                continue
            original = original.float()
            difference = changed.float() - original
            energy = float(difference.pow(2).sum())
            if energy**0.5 <= settings.minimum_change * float(original.norm()):
                skipped += 1
                continue
            probe = min(settings.rank + 16, *difference.shape)
            torch.manual_seed(0)
            u, s, v = torch.svd_lowrank(difference, q=probe, niter=6)
            rank = choose_rank(s, energy, settings)
            root = s[:rank].clamp(min=0).sqrt()
            stem = f"diffusion_model.{name.removesuffix('.weight')}"
            out[f"{stem}.lora_down.weight"] = (root[:, None] * v[:, :rank].t()).to(torch.bfloat16).cpu().contiguous()
            out[f"{stem}.lora_up.weight"] = (u[:, :rank] * root[None]).to(torch.bfloat16).cpu().contiguous()
            out[f"{stem}.alpha"] = torch.tensor(float(rank))
            ranks.append(rank)
            kept_energy += float((s[:rank] ** 2).sum())
            total_energy += energy
    if not out:
        raise RuntimeError("The two models do not differ in any matrix (or share no layer names), so there is no LoRA to extract.")
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(target), metadata={"extracted_by": "LatentFlow", "method": settings.method, "rank": str(settings.rank),
                                          "threshold": str(settings.threshold)})
    return Extraction(len(ranks), skipped, sum(ranks) / len(ranks), (kept_energy / total_energy) ** 0.5, unmatched)
