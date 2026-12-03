"""Continuing a training from a saved LoRA (and its optimizer state), or starting from an existing LoRA."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch

_STATE = "latest_optimizer_state.pt"
_STEP_NAME = re.compile(r"_step(\d+)\.safetensors$")


@dataclass
class ResumePoint:
    weights: Path
    step: int
    optimizer_state: Path | None  # only when it belongs to the same step


def _state_step(file: Path) -> int | None:
    if not file.is_file():
        return None
    return int(torch.load(file, map_location="cpu", weights_only=True).get("step", 0))


def _step_of(weights: Path) -> int | None:
    from safetensors import safe_open

    with safe_open(str(weights), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    if "ss_steps" in metadata:
        return int(metadata["ss_steps"])
    named = _STEP_NAME.search(weights.name)
    if named:
        return int(named[1])
    summary = weights.parent / "run_summary.json"
    if summary.is_file():
        data = json.loads(summary.read_text(encoding="utf-8"))
        if data.get("lora") == weights.name:
            return int(data.get("steps", 0))
    return _state_step(weights.parent / _STATE)


def find_resume_point(path: Path) -> ResumePoint:
    """``path``: a LoRA file written by a training, or a run's output folder (its newest checkpoint is taken)."""
    if path.is_dir():
        candidates = [(step, f) for f in path.glob("*.safetensors") if (step := _step_of(f)) is not None]
        if not candidates:
            raise RuntimeError(f"Resume: no checkpoint with a known step in {path}.")
        path = max(candidates)[1]
    if not path.is_file() or path.suffix != ".safetensors":
        raise RuntimeError(f"Resume: checkpoint not found: {path}")
    step = _step_of(path)
    if step is None:
        raise RuntimeError(f"Resume: the step of {path.name} is unknown (no step in the name, run_summary.json or optimizer "
                           "state). To start from these weights use 'Warm-Start LoRA' on the LoRA node instead.")
    state = path.parent / _STATE
    return ResumePoint(path, step, state if _state_step(state) == step else None)


def load_optimizer(optimizer: torch.optim.Optimizer, file: Path) -> None:
    saved = torch.load(file, map_location="cpu", weights_only=True)["optimizer_state_dict"]
    optimizer.load_state_dict(saved)
