"""Segmentation Model and Segmentation Loss on their own ("Run Up To"): they check their setup.

Both run for real inside training (Trainer Engine with a Segmentation Model in the graph); a graph
pass only reports whether the checkpoint and the segmenter's code can be found.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from latentflow.core.types import GraphNode
from latentflow.execution.core import ExecutionContext, NodeResult, executor


@executor("segmentation_model")
async def segmentation_model(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    from latentflow.models.segmentation import SEGMENTERS

    family = str(node.params.get("family") or "SAM 3.1")
    if family not in SEGMENTERS:
        raise RuntimeError(f"Segmentation Model: unknown family '{family}'.")
    raw = str(node.params.get("checkpoint") or "").strip()
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = ctx.workspace.parent / path
    if not path.is_file():
        raise RuntimeError(f"Segmentation Model: checkpoint not found: {raw}")
    size = f"{path.stat().st_size / 2**30:.2f} GB"
    return NodeResult(values={"prediction": []}, label=family, value=size,
                      details={"kind": "model", "shape": f"{family} checkpoint {path.name} ({size}); runs inside training"})


@executor("segmentation_loss")
async def segmentation_loss(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    weights = {k: float(node.params.get(k, d)) for k, d in (("mask_weight", 1.0), ("score_weight", 1.0), ("presence_weight", 0.5))}
    summary = ", ".join(f"{k}={v:g}" for k, v in weights.items())
    return NodeResult(values={"loss": {"node": node.id, "value": None}}, label="Segmentation Loss", value=summary,
                      details={"kind": "metric", "shape": f"{summary}; computed inside training"})
