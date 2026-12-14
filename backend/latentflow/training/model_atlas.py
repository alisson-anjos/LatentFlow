"""Read-only module metadata. Never retain tensors or materialize model weights."""

from collections import Counter
from typing import Any

from torch import nn


def inspect_model(model: nn.Module, block_names: list[str]) -> list[dict[str, Any]]:
    """Registration order, with shared parameters counted at their first owner."""
    rows: dict[str, dict[str, Any]] = {}
    indices = {name: i for i, name in enumerate(block_names)}
    candidates: dict[str, str] = {}
    for path, module in model.named_modules():
        rows[path] = dict(path=path, kind=type(module).__name__, total=0, trainable=0,
                          tensors=[], gradient=None, stack=isinstance(module, nn.ModuleList))
        # Diagnostics drops wrapper prefixes. Avoid attributing a combined norm
        # to an individual block when two branches share the same suffix.
        suffix = ".".join(path.split(".")[-2:])
        if suffix in indices:
            candidates[path] = suffix

    counts = Counter(candidates.values())
    for path, suffix in candidates.items():
        if counts[suffix] == 1:
            rows[path]["gradient"] = indices[suffix]

    for name, parameter in model.named_parameters():
        owner, _, key = name.rpartition(".")
        row = rows[owner]
        row["tensors"].append(dict(name=key, shape=list(parameter.shape),
                                   dtype=str(parameter.dtype).removeprefix("torch."),
                                   device=str(parameter.device), trainable=parameter.requires_grad))
        row["total"] += parameter.numel()
        if parameter.requires_grad:
            row["trainable"] += parameter.numel()

    # Packed NVFP4 weights are buffers. Count logical elements without expanding the weight property.
    from latentflow.models.common.nvfp4 import NVFP4Linear
    for path, module in model.named_modules():
        if isinstance(module, NVFP4Linear):
            rows[path]["total"] += module.out_features * module.in_features
            rows[path]["tensors"].append(dict(name="weight", shape=[module.out_features, module.in_features],
                                              dtype="nvfp4", device=str(module.packed.device), trainable=False))

    for path in reversed(rows):
        if path:
            parent = rows[path.rpartition(".")[0]]
            for field in ("total", "trainable"):
                parent[field] += rows[path][field]
    return list(rows.values())
