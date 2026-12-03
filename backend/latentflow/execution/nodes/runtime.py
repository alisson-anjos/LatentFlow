"""Training companions that can also be exercised on their own: alerts, tracking, sync, optimizer, mixer."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any

from latentflow.core.types import GraphNode
from latentflow.engine.trackers import ExperimentTracker
from latentflow.execution.core import ExecutionContext, NodeResult, executor, in_thread


def _post(url: str, payload: dict[str, Any]) -> int:
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": "LatentFlow-TriggerAlert/1.0"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return int(response.status)


@executor("trigger_alert")
async def trigger_alert(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    """Running the graph up to an alert fires it once as a test, so sound and webhook can be verified."""
    action = str(node.params.get("action_type", "sound_chime"))
    message = str(node.params.get("custom_message", "")).strip() or f"Test alert from '{ctx.plan.workflow_name}'"
    sound = {"sound_beep": "beep", "sound_alarm": "alarm"}.get(action, str(node.params.get("sound_style", "chime")))
    plays = action.startswith("sound")
    await ctx.emit({"type": "trigger_alert", "node_id": node.id, "event": "test", "step": 0,
                    "sound": sound if plays else "none", "message": message})
    await ctx.log("warn", f"[TriggerAlert] {message}")
    delivered = "sound" if plays else "log"
    if action in ("webhook_post", "sound_and_webhook"):
        url = str(node.params.get("webhook_url", "")).strip()
        if not url.startswith(("http://", "https://")):
            raise RuntimeError("trigger_alert: set a valid 'Webhook URL' for this action.")
        status = await in_thread(_post, url, {"content": message, "text": message, "event": "test"})
        delivered += f" + webhook HTTP {status}"
    return NodeResult(label="Test alert", value=delivered, details={"kind": "text", "text": message})


@executor("metrics_monitor")
async def metrics_monitor(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    metrics = inputs.get("metrics") or {}
    scalars = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))} if isinstance(metrics, dict) else {}
    tracker = ExperimentTracker(node.params, ctx.plan.workflow_name, ctx.plan.summary)
    for notice in tracker.start():
        await ctx.log("info", notice)
    if scalars:
        tracker.log_scalars(1, scalars)
    tracker.close()
    value = ", ".join(f"{k}={v:.3f}" for k, v in list(scalars.items())[:3]) or "no metrics received yet"
    return NodeResult(label="Tracked", value=value, details={"kind": "json", "metrics": scalars})


@executor("checkpoint_sync")
async def checkpoint_sync(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    """Checks that the destination is usable; uploads happen when training writes checkpoints."""
    provider = str(node.params.get("provider", "huggingface_hub"))
    if provider == "local_copy":
        folder = Path(str(node.params.get("local_backup_dir") or "./workspace/backups")).expanduser()
        if not folder.is_absolute():
            folder = ctx.workspace.parent / folder
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".latentflow_write_test"
        probe.write_text("ok")
        probe.unlink()
        target = str(folder)
    elif provider == "huggingface_hub":
        repo = str(node.params.get("hf_repo_id", "")).strip()
        if not repo:
            raise RuntimeError("checkpoint_sync: set the HuggingFace Repo ID.")
        from huggingface_hub import HfApi

        token = str(node.params.get("hf_token", "")).strip() or os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("checkpoint_sync: no HuggingFace token (set it on the node or HF_TOKEN).")
        user = await in_thread(lambda: HfApi().whoami(token=token)["name"])
        target = f"{repo} (token of {user})"
    else:
        url = str(node.params.get("s3_bucket_url", "")).strip()
        if not url.startswith("s3://"):
            raise RuntimeError("checkpoint_sync: set the bucket URL (s3://bucket/prefix).")
        target = url
    return NodeResult(label="Destination ready", value=target, details={"kind": "text", "text": target})


@executor("optimizer")
async def optimizer(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    import torch

    from latentflow.engine.optimizers import build_optimizer

    probe = torch.nn.Parameter(torch.zeros(4, 4))
    instance, label = build_optimizer([probe], dict(node.params))
    probe.grad = torch.ones_like(probe)
    instance.step()  # fails here if the optimizer cannot run in this environment
    lr = float(node.params.get("learning_rate", 1e-4))
    return NodeResult(values={"optimizer": dict(node.params)}, label="Optimizer", value=f"{label} · lr {lr:.1e}")


@executor("loss_mixer")
async def loss_mixer(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    terms = [(float(node.params.get(f"weight_{i}", 1.0)), inputs.get(f"loss_{i}")) for i in range(1, 5)]
    terms = [(w, v) for w, v in terms if v is not None]
    if not terms:
        raise RuntimeError("loss_mixer: connect at least one loss.")
    parts, measured = [], []
    for weight, value in terms:
        if isinstance(value, (int, float)):
            measured.append(weight * float(value))
            parts.append(f"{weight:g} * {float(value):.5f}")
        elif isinstance(value, dict) and "value" in value:  # an auxiliary loss that was just measured
            measured.append(weight * value["value"])
            parts.append(f"{weight:g} * {value['value']:.5f}")
        elif isinstance(value, dict) and "formula" in value:
            parts.append(f"{weight:g} * ({value['formula']})")
        else:
            raise RuntimeError("loss_mixer: an input is not implemented yet.")
    if len(measured) == len(terms):
        total = sum(measured)
        return NodeResult(values={"loss": total}, label="Combined", value=f"{total:.5f}")
    formula = " + ".join(parts)
    return NodeResult(values={"loss": {"formula": formula}}, label="Combined", value=formula, details={"kind": "text", "text": formula})
