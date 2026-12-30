"""Chaining trainings: where a run writes its files, and the ``@latest:<output name>`` reference.

A training queued behind another cannot know the other's folder in advance (each run writes to
``<output dir>/<run id>``). ``@latest:<output name>`` in a path field names "the final LoRA of the newest
completed run with that output name" and is resolved only when the training starts, so a queue of passes
(high → mid → low, each on its own dataset) can run unattended.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

REFERENCE_PREFIX = "@latest:"


def safe_output_name(raw: Any) -> str:
    """The output name as the trainer writes it to disk (``.safetensors`` dropped, odd characters → ``_``)."""
    name = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(raw or "lora"))
    return name.removesuffix(".safetensors") or "lora"


def output_root(trainer: dict[str, Any], workspace: Path) -> Path:
    """The Trainer's Output Directory; a relative one is read from the folder that holds the workspace."""
    out = str(trainer.get("output_dir", "") or "").strip()
    root = Path(out).expanduser() if out else workspace / "runs"
    return root if root.is_absolute() else workspace.parent / root


def per_run_folder(trainer: dict[str, Any]) -> bool:
    return bool(trainer.get("per_run_folder", True))


def run_output_folder(trainer: dict[str, Any], run_id: str, workspace: Path) -> Path:
    root = output_root(trainer, workspace)
    return root / run_id if per_run_folder(trainer) else root


def reference_name(value: Any) -> str | None:
    """``"@latest:my_lora"`` → ``"my_lora"``; any other value → ``None``."""
    text = str(value or "").strip()
    if not text.lower().startswith(REFERENCE_PREFIX):
        return None
    name = text[len(REFERENCE_PREFIX):].strip()
    if not name:
        raise RuntimeError(f"'{text}' names no run: write {REFERENCE_PREFIX}<Output Filename of the earlier training>.")
    return safe_output_name(name)


def trainer_params(graph: dict[str, Any]) -> dict[str, Any]:
    return next((node.get("params", {}) or {} for node in graph.get("nodes", []) if node.get("type") == "trainer_engine"), {})


def warm_start_reference(graph: dict[str, Any] | None) -> str | None:
    """The output name a graph's Continue From LoRA refers to with ``@latest:``, if any."""
    for node in (graph or {}).get("nodes", []):
        try:
            name = reference_name((node.get("params", {}) or {}).get("init_from_lora_path"))
        except RuntimeError:
            continue
        if name:
            return name
    return None


def graph_output_name(graph: dict[str, Any] | None) -> str | None:
    trainer = trainer_params(graph or {})
    return safe_output_name(trainer.get("output_name") or "lora") if trainer else None


def _final_checkpoint(folder: Path, name: str) -> Path | None:
    final = folder / f"{name}.safetensors"
    if final.is_file():
        return final
    steps = sorted(folder.glob(f"{name}_step*.safetensors"))
    return steps[-1] if steps else None


def resolve_reference(name: str, completed_runs: Iterable[tuple[str, dict[str, Any]]], workspace: Path) -> Path:
    """The final LoRA of the first run in ``completed_runs`` (newest first) whose output name is ``name``."""
    for run_id, graph in completed_runs:
        trainer = trainer_params(graph)
        if not trainer or safe_output_name(trainer.get("output_name") or "lora") != name:
            continue
        found = _final_checkpoint(run_output_folder(trainer, run_id, workspace), name)
        if found:
            return found
    raise RuntimeError(f"{REFERENCE_PREFIX}{name}: no completed training with Output Filename '{name}' has a saved LoRA. "
                       "Check the name, or that the earlier training finished.")


def resolve_path_reference(value: str, workspace: Path) -> tuple[Path, str] | None:
    """Resolve ``value`` when it is an ``@latest:`` reference, from the run history in the database."""
    name = reference_name(value)
    if name is None:
        return None
    from latentflow.core.database import db_completed_training_graphs

    return resolve_reference(name, db_completed_training_graphs(), workspace), name
