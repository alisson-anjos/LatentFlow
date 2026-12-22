"""Configuration nodes: they validate their settings and hand them to whoever consumes them."""

from __future__ import annotations

from typing import Any

from latentflow.core.loss_parser import compile_loss_expression
from latentflow.core.types import GraphNode
from latentflow.execution.core import ExecutionContext, NodeResult, executor


@executor("custom_loss")
async def custom_loss(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    formula = str(node.params.get("formula", "mse(pred, target)"))
    compile_loss_expression(formula)  # raises on unsafe or invalid syntax
    return NodeResult(values={"loss": {"formula": formula}}, label="Formula", value=formula)


@executor("lora_adapter")
async def lora_adapter(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    kind = str(node.params.get("adapter_type", "LoRA"))
    rank, alpha = int(node.params.get("rank", 16)), float(node.params.get("alpha", 16))
    if kind not in ("Full Fine-Tune", "OFT", "Full (diff)") and (rank < 1 or alpha <= 0):
        raise RuntimeError("lora_adapter: rank and alpha must be positive.")
    value = kind if kind == "Full Fine-Tune" else f"{kind} r{rank} α{alpha:g}"
    return NodeResult(values={"lora": dict(node.params)}, label="Adapter", value=value)


@executor("masked_loss")
async def masked_loss(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    from latentflow.training.masked_loss import MaskedLoss

    upstream = inputs.get("loss")
    if upstream is None:
        raise RuntimeError("masked_loss: connect the loss it masks (a Custom Loss node).")
    settings = MaskedLoss.from_params(node.params)
    shown = upstream if isinstance(upstream, dict) else {"value": upstream}
    return NodeResult(values={"loss": {**shown, "mask": dict(node.params)}}, label="Mask", value=settings.summary())


@executor("merged_middle")
async def merged_middle(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    p = node.params
    first, last = int(p.get("first_blocks", 4)), int(p.get("last_blocks", 16))
    return NodeResult(values={"merged_middle": {**p, "key": inputs.get("spatial_key")}}, label="Merged Middle",
                      value=f"{first} native → 1x4x4 → {last} native")


@executor("spatial_key")
async def spatial_key(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    p = node.params
    return NodeResult(values={"spatial_key": dict(p)}, label="Spatial Key",
                      value=f"rank {int(p.get('rank', 256))} + {int(p.get('flow_blocks', 2))} blocks")


@executor("patch_plan")
async def patch_plan(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    from latentflow.models.minimax_h3.video_patches import FlexPatch

    p = node.params
    coarse = str(p.get("coarse_patch", "none"))
    plan = FlexPatch(8, str(p.get("fine_patch", "2x2x2")), coarse, float(p.get("coarse_from", 0.7)),
                     bool(p.get("level_embedding", True)))
    fine = plan.fine
    value = fine if plan.coarse is None else f"{plan.coarse} ≥{plan.coarse_from:g} → {fine}"
    return NodeResult(values={"patch_plan": dict(p)}, label="Patch Plan", value=value)
