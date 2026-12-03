"""Device selection and kernel configuration, probed on the actual machine."""

from __future__ import annotations

from typing import Any

from latentflow.core.types import GraphNode
from latentflow.engine.kernels import resolve_and_apply_kernels
from latentflow.execution.core import ExecutionContext, NodeResult, executor, in_thread


@executor("gpu_device")
async def gpu_device(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    import torch

    requested = [g.strip() for g in str(node.params.get("gpu_ids", "cuda:0")).split(",") if g.strip()]
    available = torch.cuda.device_count() if torch.cuda.is_available() else 0
    missing = [g for g in requested if g.startswith("cuda") and int(g.partition(":")[2] or 0) >= available]
    if str(node.params.get("execution_target", "local_gpu")) == "local_gpu" and missing:
        raise RuntimeError(f"GPU target {missing} not available ({available} CUDA device(s) detected).")
    names = [torch.cuda.get_device_name(i) for i in range(available)]
    device = {"ids": requested, "names": names}
    return NodeResult(values={"device": device}, label="Device", value=names[0] if names else "CPU",
                      details={"kind": "json", **device})


@executor("kernel_accelerator")
async def kernel_accelerator(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    plan = await in_thread(resolve_and_apply_kernels, node.params, False)
    device = {**(inputs.get("device") or {}), "attention_kernel": plan.resolved}
    return NodeResult(values={"device": device}, label="Kernel", value=str(plan.resolved),
                      details={"kind": "json", "gpu": plan.gpu_name, "tf32": plan.tf32_enabled})
