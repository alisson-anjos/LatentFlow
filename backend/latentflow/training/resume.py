"""Continuing a training from a saved LoRA (and its optimizer state), or starting from an existing LoRA."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from latentflow.training.run_chain import per_run_folder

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
        candidates = [
            (step, f) for f in path.glob("*.safetensors")
            if not f.stem.endswith("_best") and (step := _step_of(f)) is not None
        ]
        if not candidates:
            raise RuntimeError(f"Resume: no checkpoint with a known step in {path}.")
        path = max(candidates)[1]
    if not path.is_file() or path.suffix != ".safetensors":
        raise RuntimeError(f"Resume: checkpoint not found: {path}")
    step = _step_of(path)
    if step is None:
        raise RuntimeError(f"Resume: the step of {path.name} is unknown (no step in the name, run_summary.json or optimizer "
                           "state). To start from these weights use 'Continue From LoRA' on the LoRA node instead.")
    state = path.parent / _STATE
    return ResumePoint(path, step, state if _state_step(state) == step else None)


def find_latest_tab_checkpoint(tab_id: str, output_root: Path, output_name: str,
                               backbone: dict) -> ResumePoint | None:
    from latentflow.core.database import db_previous_training_graphs

    identity = ("architecture", "model_source", "local_model_path")
    numbered = re.compile(re.escape(output_name) + r"_step\d+\.safetensors$")
    for run_id, graph in db_previous_training_graphs(tab_id):
        nodes = graph.get("nodes", [])
        if not any(node.get("type") == "trainer_engine" for node in nodes):
            continue
        model = next((node.get("params", {}) for node in nodes if node.get("type") == "dit_model"), {})
        if any(model.get(key) != backbone.get(key) for key in identity):
            continue
        trainer = next((node.get("params", {}) or {} for node in nodes if node.get("type") == "trainer_engine"), {})
        folder = output_root / run_id if per_run_folder(trainer) else output_root
        candidates = [
            (step, file) for file in folder.glob("*.safetensors")
            if (file.name == f"{output_name}.safetensors" or numbered.fullmatch(file.name))
            and (step := _step_of(file)) is not None
        ]
        if candidates:
            return find_resume_point(max(candidates)[1])
    return None


def validate_resume_adapter(weights: Path, spec) -> None:
    """Reject adapter conversions before caching or loading the base model."""
    from safetensors import safe_open

    with safe_open(str(weights), framework="pt", device="cpu") as handle:
        keys = handle.keys()
        metadata = handle.metadata() or {}
    settings = json.loads(metadata.get("latentflow_training_config", "{}"))
    original = settings.get("lora", {}).get("adapter_type")
    markers = {
        "LoRA": (".lora_down.weight", ".lora_A", ".lora_A.student_high", ".lora_A.student_low"),
        "DoRA": (".lora_down.weight",),
        "LoHa": (".hada_w1_a",),
        "LoKr": (".lokr_w1", ".lokr_w1_a"),
        "GLoRA": (".a1.weight",),
        "OFT": (".oft_blocks",),
        "Full (diff)": (".diff",),
    }
    marker = markers.get(spec.kind, ())
    decomposed = any(key.endswith(".dora_scale") for key in keys)
    if ((original and original != spec.kind) or not any(key.endswith(marker) for key in keys)
            or decomposed != spec.decomposed):
        raise RuntimeError(f"Resume: '{weights.name}' does not match the selected {spec.kind} adapter type "
                           "or weight decomposition setting. Restore the original adapter type or start fresh.")


def load_optimizer(optimizer: torch.optim.Optimizer, file: Path) -> None:
    saved = torch.load(file, map_location="cpu", weights_only=True)["optimizer_state_dict"]
    optimizer.load_state_dict(saved)


def load_control_flow_state(file: Path) -> dict:
    """Read optional control-flow resume state stored alongside optimizer_state_dict."""
    try:
        saved = torch.load(file, map_location="cpu", weights_only=True)
        data = saved.get("control_flow_state") if isinstance(saved, dict) else None
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}
