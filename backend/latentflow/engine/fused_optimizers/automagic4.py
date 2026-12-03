"""Automagic v4 (experimental upstream).

Algorithm by Ostris, from ai-toolkit (https://github.com/ostris/ai-toolkit,
``toolkit/optimizers/automagic4.py``), MIT License, Copyright (c) 2023 Ostris, LLC.
Reimplemented here on top of LatentFlow's Automagic3.

On top of v3: elements whose gradient power is above a reference quantile take a smaller, Newton-like
step, so sensitive tensors do not overshoot; the learning rate vote is re-centred on the flip rate a
weight shows at a chosen ``step_target``. The very first step only measures.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch

from latentflow.engine.fused_optimizers import sign_history
from latentflow.engine.fused_optimizers.automagic3 import Automagic3


class Automagic4(Automagic3):
    def __init__(self, params: Iterable[torch.nn.Parameter], *args: Any, sensitivity_quantile: float = 0.9,
                 step_target: float = 0.1, **kwargs: Any) -> None:
        if not 0.0 < sensitivity_quantile <= 1.0:
            raise ValueError("sensitivity_quantile must be in (0, 1]")
        if not 0.0 < step_target < 2.0:
            raise ValueError("step_target must be in (0, 2)")
        self.sensitivity_quantile = float(sensitivity_quantile)
        self.neutral_flip_rate = 0.5 + math.asin(step_target / 2.0) / math.pi
        super().__init__(params, *args, **kwargs)

    def _index_groups(self) -> None:
        super()._index_groups()
        count = len(self.param_groups)
        self._reference: list[torch.Tensor | None] = [None] * count
        self._measured: list[list[tuple[torch.Tensor, int]]] = [[] for _ in range(count)]

    def initial_state(self, p: torch.Tensor, group: dict[str, Any]) -> dict[str, Any]:
        fresh = not self.state[p]
        state = super().initial_state(p, group)
        reference = self._reference[self._group_of[p]]
        if fresh and reference is not None:
            state["reference"] = reference.to(p.device, copy=True)
        return state

    def vote(self, p: torch.Tensor, step: torch.Tensor, state: dict[str, Any]) -> None:
        window = sign_history.push(state, step > 0)
        if window is None:
            return
        flips = (window[1:] ^ window[:-1]).sum(0, dtype=torch.int16)
        weight = step.abs().reshape(-1)
        total = weight.sum()
        self.add_vote(p, total * self.neutral_flip_rate - (weight * flips).sum() / (window.shape[0] - 1), total)

    def update(self, p: torch.Tensor, grad: torch.Tensor, group: dict[str, Any]) -> None:
        state = self.initial_state(p, group)
        grad = grad.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
        beta2, eps = group["beta2"], group["eps"]
        squared = grad * grad
        if p.dim() >= 2:
            row = state["row"].mul_(beta2).add_(squared.mean(dim=-1) + eps, alpha=1.0 - beta2)
            col = state["col"].mul_(beta2).add_(squared.mean(dim=-2) + eps, alpha=1.0 - beta2)
            log_v = (row.log().mean(-1) - row.mean(-1).log() + col.log().mean(-1)).mean()
            inverse = self.inverse_from_factors(row, col)
        else:
            v = state["second_moment"].mul_(beta2).add_(squared, alpha=1.0 - beta2) + eps
            log_v = v.log().mean()
            inverse = v.rsqrt()
        state["step"] += 1
        correction = 1.0 - beta2 ** state["step"]
        self._measured[self._group_of[p]].append((0.5 * (log_v - math.log(correction)), p.numel()))
        reference = state.get("reference")
        if reference is None:
            return  # first step: only measure
        step = self.clipped(grad * inverse, group)
        step.mul_((inverse * (reference * math.sqrt(correction))).clamp(max=1.0))
        self.vote(p, step, state)
        self.apply(p, step, group, state)

    @staticmethod
    def inverse_from_factors(row: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
        from latentflow.engine.fused_optimizers.automagic2 import _inverse_root

        return _inverse_root(row, col)

    def _update_references(self) -> None:
        """Element weighted quantile of this step's per tensor sensitivities."""
        for index, group in enumerate(self.param_groups):
            if not self._measured[index]:
                continue
            values = torch.stack([v for v, _ in self._measured[index]])
            weights = torch.tensor([n for _, n in self._measured[index]], dtype=torch.float64, device=values.device)
            order = values.argsort()
            cumulative = weights[order].cumsum(0)
            position = torch.searchsorted(cumulative, cumulative[-1:] * self.sensitivity_quantile)
            reference = values[order][position.clamp(max=len(order) - 1)].squeeze(0).exp()
            self._reference[index] = reference
            for p in group["params"]:
                state = self.state.get(p)
                if state:
                    state["reference"] = reference.to(p.device, copy=True)
            self._measured[index] = []

    def apply_votes(self) -> None:
        self._update_references()
        super().apply_votes()

    def load_state_dict(self, state_dict) -> None:
        super().load_state_dict(state_dict)
        for index, group in enumerate(self.param_groups):
            for p in group["params"]:
                state = self.state.get(p)
                if state and "reference" in state:
                    self._reference[index] = state["reference"].clone()
                    break
