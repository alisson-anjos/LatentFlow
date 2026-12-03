"""Learning-rate and timestep schedules, evaluated for real so they can be inspected."""

from __future__ import annotations

from typing import Any

import numpy as np

from latentflow.core.types import GraphNode
from latentflow.engine.lr_schedule import compute_scheduled_lr
from latentflow.engine.noise_schedule import sample_timesteps
from latentflow.execution.core import ExecutionContext, NodeResult, executor, in_thread


@executor("lr_scheduler")
async def lr_scheduler(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    steps = max(1, int(ctx.plan.summary.get("steps", 100) or 100))
    base = float(ctx.plan.summary.get("learning_rate", 1e-4) or 1e-4)
    points = sorted({max(1, round(steps * i / 20)) for i in range(21)})
    curve = [{"step": s, "lr": compute_scheduled_lr(base, s, steps, node.params)} for s in points]
    return NodeResult(values={"scheduler": dict(node.params)}, label="Peak LR", value=f"{max(p['lr'] for p in curve):.2e}",
                      details={"kind": "json", "curve": curve})


@executor("noise_scheduler")
async def noise_scheduler(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    samples = await in_thread(sample_timesteps, node.params, 4000)
    histogram = np.histogram(samples, bins=20, range=(0.0, 1.0))[0].tolist()
    return NodeResult(values={"schedule": dict(node.params)}, label="Mean t", value=f"{float(np.mean(samples)):.3f}",
                      details={"kind": "json", "histogram": histogram})
