"""The reinforcement learning nodes inside a graph pass: they act during training, on generated samples."""

from __future__ import annotations

from typing import Any

from latentflow.core.types import GraphNode
from latentflow.execution.core import ExecutionContext, NodeResult, executor
from latentflow.training.rl.stage import build_rl_stage


@executor("rl_objective")
async def rl_objective(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    stage = build_rl_stage(ctx.plan)
    summary = f"{stage.group} samples every {stage.every} steps"
    return NodeResult(values={"loss": {"node": node.id, "value": 0.0}}, label="Flow-GRPO", value=summary,
                      details={"kind": "config", "reward weight": stage.weight, "KL beta": stage.beta})
