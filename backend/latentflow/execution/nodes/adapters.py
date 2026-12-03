"""Tensor Adapter: reshapes the channel dimension of latents or conditioning with a fresh projection."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from latentflow.core.types import GraphNode
from latentflow.execution.core import ExecutionContext, NodeResult, executor


def _project(tensor: Any, target: int, dim: int, init: str) -> Any:
    import torch

    source = tensor.shape[dim]
    layer = torch.nn.Linear(source, target)
    generator = torch.Generator().manual_seed(0)
    if init == "zeros":
        torch.nn.init.zeros_(layer.weight)
    else:
        torch.nn.init.xavier_uniform_(layer.weight, generator=generator)
    torch.nn.init.zeros_(layer.bias)
    with torch.no_grad():
        return layer(tensor.float().movedim(dim, -1)).movedim(-1, dim).to(tensor.dtype)


@executor("tensor_adapter")
async def tensor_adapter(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    target = int(node.params.get("target_channels_or_dim", 24))
    init = str(node.params.get("init_method", "xavier_uniform"))
    values: dict[str, Any] = {"signal": inputs.get("signal")}
    shapes = []
    for port, key, dim in (("latent", "latent", 1), ("conditioning", "embeds", -1)):
        samples = inputs.get(port) or []
        adapted = [replace(s, tensors={**s.tensors, key: _project(s.tensors[key], target, dim, init)}) for s in samples]
        values[port] = adapted
        if adapted:
            shapes.append(f"{port} {list(adapted[0].tensors[key].shape)}")
    summary = ", ".join(shapes) or "no tensors connected"
    return NodeResult(values=values, label="Adapted", value=summary, details={"kind": "tensor", "shape": summary,
                      "stats": "freshly initialised projection (it learns only inside training, which does not use it yet)"})
