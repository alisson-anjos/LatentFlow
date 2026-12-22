"""Graph executors for LatentFlow's training control-flow nodes."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from latentflow.core.types import GraphNode
from latentflow.engine.data_pipeline import Item
from latentflow.engine.noise_schedule import sample_timesteps
from latentflow.execution.core import ExecutionContext, NodeResult, executor, in_thread


def _describe_condition(params: dict[str, Any]) -> str:
    kind = str(params.get("condition", "step_gte") or "step_gte")
    if kind == "step_gte":
        return f"step >= {int(params.get('switch_step', 500) or 500)}"
    if kind == "progress_gte":
        return f"progress >= {float(params.get('switch_progress', 0.5) or 0.5):.0%}"
    if kind == "ema_loss_lte":
        return f"EMA loss <= {float(params.get('loss_threshold', 0.10) or 0.10):g}"
    if kind == "step_range":
        start = int(params.get("switch_step", 1) or 1)
        end = int(params.get("end_step", 0) or 0)
        return f"steps {start}..{end or 'end'}"
    if kind == "every_n_steps":
        return f"every {max(1, int(params.get('every_n', 4) or 1))} steps"
    return kind


@executor("dataset_switch")
async def dataset_switch(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    raw_a = inputs.get("media") or []
    raw_b = inputs.get("b") or []
    items_a = [replace(item, stream_tag=f"{node.id}:A") for item in raw_a if isinstance(item, Item)]
    items_b = [replace(item, stream_tag=f"{node.id}:B") for item in raw_b if isinstance(item, Item)]
    combined = [*items_a, *items_b]
    mode = str(node.params.get("mode", "switch_at_condition") or "switch_at_condition")
    if mode == "alternate_steps":
        rule = f"{int(node.params.get('steps_a', 4) or 4)}A / {int(node.params.get('steps_b', 1) or 1)}B"
    elif mode == "weighted_mix":
        rule = f"{float(node.params.get('prob_b', 0.5) or 0.5):.0%} B"
    else:
        rule = _describe_condition(node.params)
    summary = f"A:{len(items_a)} | B:{len(items_b)} ({rule})"
    return NodeResult(
        values={"media": combined, "text": combined, "guide": combined},
        label="Dataset Switch",
        value=summary,
        details={
            "kind": "json",
            "mode": mode,
            "rule": rule,
            "count_a": len(items_a),
            "count_b": len(items_b),
            "total": len(combined),
        },
    )


@executor("noise_schedule_switch")
async def noise_schedule_switch(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    sched_a = inputs.get("schedule_a") if isinstance(inputs.get("schedule_a"), dict) else {}
    sched_b = inputs.get("schedule_b") if isinstance(inputs.get("schedule_b"), dict) else {}
    samples_a = await in_thread(sample_timesteps, sched_a or {"distribution": "uniform"}, 1000)
    samples_b = await in_thread(sample_timesteps, sched_b or {"distribution": "uniform"}, 1000)
    rule = _describe_condition(node.params)
    return NodeResult(
        values={"schedule": {"switch": dict(node.params), "schedule_a": sched_a, "schedule_b": sched_b}},
        label="Noise Switch",
        value=f"A {float(np.mean(samples_a)):.2f} -> B {float(np.mean(samples_b)):.2f}",
        details={
            "kind": "json",
            "rule": rule,
            "mean_t_a": round(float(np.mean(samples_a)), 4),
            "mean_t_b": round(float(np.mean(samples_b)), 4),
            "transition_steps": int(node.params.get("transition_steps", 0) or 0),
        },
    )


@executor("loss_gate")
async def loss_gate(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    rule = _describe_condition(node.params)
    w_true = float(node.params.get("weight_true", 1.0) if node.params.get("weight_true") is not None else 1.0)
    w_false = float(node.params.get("weight_false", 0.0) if node.params.get("weight_false") is not None else 0.0)
    return NodeResult(
        values={
            "loss": {
                "gate": dict(node.params),
                "loss_true": inputs.get("loss_true"),
                "loss_false": inputs.get("loss_false"),
            }
        },
        label="Loss Gate",
        value=f"if {rule}",
        details={
            "kind": "json",
            "rule": rule,
            "weight_true": w_true,
            "weight_false": w_false,
            "ramp_steps": int(node.params.get("ramp_steps", 50) or 0),
            "has_false_branch": inputs.get("loss_false") is not None,
        },
    )


@executor("training_guard")
async def training_guard(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    p = node.params
    active: list[str] = []
    if p.get("save_best_checkpoint", True):
        active.append("best")
    if p.get("skip_grad_spike", True):
        active.append(f"spike>{float(p.get('max_grad_spike', 10.0) or 10.0):g}")
    if p.get("reduce_lr_on_plateau", False):
        active.append("lr-plateau")
    if p.get("early_stop_on_plateau", False):
        active.append(f"stop@{int(p.get('patience_steps', 150) or 150)}")
    summary = ", ".join(active) if active else "monitoring"
    return NodeResult(
        values={},
        label="Training Guard",
        value=summary,
        details={"kind": "json", "rules": active, "min_steps": int(p.get("min_steps", 50) or 0)},
    )


@executor("validation_evaluator")
async def validation_evaluator(node, inputs, ctx):
    return NodeResult(values={"metrics": inputs["metrics"]}, label="Validation", value=str(len(inputs["validation"])))


@executor("prior_preservation")
async def prior_preservation(node, inputs, ctx):
    return NodeResult(values={}, label="Prior Preservation", value=str(node.params.get("weight", .1)))


@executor("base_distillation")
async def base_distillation(node, inputs, ctx):
    return NodeResult(values={}, label="Distill from Base", value=f"x{float(node.params.get('weight', 1.0)):g}")
