"""Common machinery of fused optimizers.

A hook runs as soon as autograd has finished a parameter's gradient: the parameter is updated and the
gradient freed, so the whole gradient of the model never has to exist at once. ``step()`` does nothing
for the weights. Because the gradient disappears, its squared norm is recorded for telemetry.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch


class FusedBackwardOptimizer(torch.optim.Optimizer):
    #: the training loop must not read or clip ``p.grad`` of these optimizers
    fused_backward = True

    def __init__(self, params: Iterable[torch.nn.Parameter], defaults: dict[str, Any]) -> None:
        super().__init__(params, defaults)
        #: while True gradients only accumulate; set False before the last backward of a step
        self.accumulating = False
        self._squared: dict[torch.Tensor, torch.Tensor] = {}
        self._handles = [
            p.register_post_accumulate_grad_hook(self._hook_for(group))
            for group in self.param_groups
            for p in group["params"]
            if p.requires_grad
        ]

    def _hook_for(self, group: dict[str, Any]):
        def hook(p: torch.Tensor) -> None:
            if self.accumulating or p.grad is None:
                return
            with torch.no_grad():
                grad = p.grad.float()
                self._squared[p] = grad.pow(2).sum()  # stays on the device, no synchronisation here
                self.update(p, grad, group)
            p.grad = None

        return hook

    def update(self, p: torch.Tensor, grad: torch.Tensor, group: dict[str, Any]) -> None:
        raise NotImplementedError

    def squared_gradient_norm(self, p: torch.Tensor) -> torch.Tensor | None:
        return self._squared.get(p)

    def gradient_norm(self) -> float:
        values = list(self._squared.values())
        return float(torch.stack(values).sum().sqrt()) if values else 0.0

    def mean_learning_rate(self) -> float:
        rates = [float(s["lr"]) for s in self.state.values() if "lr" in s]
        return sum(rates) / len(rates) if rates else float(self.defaults["lr"])

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()

    @torch.no_grad()
    def step(self, closure=None):
        if closure is None:
            return None
        with torch.enable_grad():
            return closure()
