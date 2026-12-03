"""Optional per-block diagnostics for the training loop."""

from __future__ import annotations

import math
import re

import torch

_BLOCK = re.compile(r"(?:^|\.)((?:\w+_)?(?:blocks|layers))\.(\d+)\.")


class BlockGradients:
    """Gradient norm of the trainable weights of every transformer block, in model order."""

    def __init__(self, model: torch.nn.Module) -> None:
        groups: dict[tuple[str, int], list[torch.nn.Parameter]] = {}
        order: dict[str, int] = {}
        for name, parameter in model.named_parameters():
            match = _BLOCK.search(name)
            if match and parameter.requires_grad:
                order.setdefault(match[1], len(order))
                groups.setdefault((match[1], int(match[2])), []).append(parameter)
        keys = sorted(groups, key=lambda k: (order[k[0]], k[1]))
        self.names = [f"{kind}.{index}" for kind, index in keys]
        self._groups = [groups[k] for k in keys]

    def measure(self, optimizer: object | None = None) -> list[float]:
        """Call after ``backward``. Fused optimizers have already freed the gradients and report them."""
        recorded = getattr(optimizer, "squared_gradient_norm", None)

        def square(p: torch.nn.Parameter) -> float:
            if recorded is not None:
                value = recorded(p)
                return 0.0 if value is None else float(value)
            return 0.0 if p.grad is None else float(p.grad.detach().float().pow(2).sum())

        norms = []
        for parameters in self._groups:
            squared = sum(square(p) for p in parameters)
            norms.append(round(math.sqrt(squared), 6))
        return norms
