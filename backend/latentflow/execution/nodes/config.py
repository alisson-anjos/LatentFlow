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
