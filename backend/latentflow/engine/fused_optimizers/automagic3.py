"""Automagic v3.

Algorithm by Ostris, from ai-toolkit (https://github.com/ostris/ai-toolkit,
``toolkit/optimizers/automagic3.py``), MIT License, Copyright (c) 2023 Ostris, LLC.
Reimplemented here on LatentFlow's fused optimizer base (second moments are kept in fp32).

One learning rate per parameter group. Each element remembers the signs of its last H updates; only
unanimous windows (step too small) and perfectly alternating ones (overshoot) vote, weighted by the
size of the update. Once per step the pooled vote moves the rate multiplicatively: ``lr *= exp(vote)``.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch

from latentflow.engine.fused_optimizers import sign_history
from latentflow.engine.fused_optimizers.automagic2 import _inverse_root, _rms, _stochastic_round_to_bf16
from latentflow.engine.fused_optimizers.base import FusedBackwardOptimizer


class Automagic3(FusedBackwardOptimizer):
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-6,
        min_lr: float = 1e-8,
        max_lr: float = 1e3,
        beta2: float = 0.999,
        eps: float = 1e-30,
        clip_threshold: float = 1.0,
        weight_decay: float = 0.0,
        polarity_history: int = 8,
    ) -> None:
        if min_lr > max_lr:
            raise ValueError(f"min_lr ({min_lr}) must be <= max_lr ({max_lr})")
        super().__init__(params, dict(lr=lr, min_lr=min_lr, max_lr=max_lr, beta2=beta2, eps=eps,
                                      clip_threshold=clip_threshold, weight_decay=weight_decay,
                                      polarity_history=max(2, min(64, int(polarity_history)))))
        self._index_groups()

    def _index_groups(self) -> None:
        self._group_of = {p: i for i, group in enumerate(self.param_groups) for p in group["params"]}
        self._votes: list[list[torch.Tensor] | None] = [None] * len(self.param_groups)

    def initial_state(self, p: torch.Tensor, group: dict[str, Any]) -> dict[str, Any]:
        state = self.state[p]
        if state:
            return state
        rate = min(max(float(group["lr"]), group["min_lr"]), group["max_lr"])
        state.update(step=0, lr=torch.tensor(rate, dtype=torch.float32, device=p.device))
        state.update(sign_history.new_state(p.numel(), group["polarity_history"], p.device))
        if p.dim() >= 2:
            state["row"] = torch.zeros(p.shape[:-1], dtype=torch.float32, device=p.device)
            state["col"] = torch.zeros(p.shape[:-2] + p.shape[-1:], dtype=torch.float32, device=p.device)
        else:
            state["second_moment"] = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
        return state

    # --- pieces the next version overrides --------------------------------------
    def inverse_root(self, p: torch.Tensor, grad: torch.Tensor, group: dict[str, Any], state: dict[str, Any]) -> torch.Tensor:
        """Update the second moment and return 1 / sqrt(v) per element."""
        beta2, eps = group["beta2"], group["eps"]
        squared = grad * grad
        if p.dim() >= 2:
            state["row"].mul_(beta2).add_(squared.mean(dim=-1) + eps, alpha=1.0 - beta2)
            state["col"].mul_(beta2).add_(squared.mean(dim=-2) + eps, alpha=1.0 - beta2)
            return _inverse_root(state["row"], state["col"])
        state["second_moment"].mul_(beta2).add_(squared, alpha=1.0 - beta2)
        return (state["second_moment"] + eps).rsqrt()

    def clipped(self, step: torch.Tensor, group: dict[str, Any]) -> torch.Tensor:
        """Trust region: bound the RMS of the update, then every element."""
        limit = group["clip_threshold"]
        step.div_((_rms(step) / limit).clamp_(min=1.0))
        return step.clamp_(-limit, limit)

    def vote(self, p: torch.Tensor, step: torch.Tensor, state: dict[str, Any]) -> None:
        window = sign_history.push(state, step > 0)
        if window is None:
            return
        length = window.shape[0]
        ones = window.sum(0, dtype=torch.int16)
        up = (ones == length) | (ones == 0)
        down = (window[1:] ^ window[:-1]).sum(0, dtype=torch.int16) == length - 1
        weight = step.abs().reshape(-1)
        self.add_vote(p, (weight * up).sum() - (weight * down).sum(), weight.sum())

    def add_vote(self, p: torch.Tensor, numerator: torch.Tensor, denominator: torch.Tensor) -> None:
        index = self._group_of[p]
        if self._votes[index] is None:
            self._votes[index] = [numerator, denominator]
        else:
            self._votes[index][0] += numerator.to(self._votes[index][0].device)
            self._votes[index][1] += denominator.to(self._votes[index][1].device)

    def apply(self, p: torch.Tensor, step: torch.Tensor, group: dict[str, Any], state: dict[str, Any]) -> None:
        rate = state["lr"]
        if p.dtype == torch.float32:
            if group["weight_decay"] != 0.0:
                step.add_(p, alpha=group["weight_decay"])
            p.addcmul_(step, rate, value=-1.0)
            return
        value = p.float()
        if group["weight_decay"] != 0.0:
            step.add_(value, alpha=group["weight_decay"])
        value.addcmul_(step, rate, value=-1.0)
        _stochastic_round_to_bf16(p, value) if p.dtype == torch.bfloat16 else p.copy_(value)

    # --- optimizer ------------------------------------------------------------------
    def update(self, p: torch.Tensor, grad: torch.Tensor, group: dict[str, Any]) -> None:
        state = self.initial_state(p, group)
        grad = grad.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)  # nothing can skip a bad gradient later
        step = self.clipped(self.inverse_root(p, grad, group, state) * grad, group)
        self.vote(p, step, state)
        state["step"] += 1
        self.apply(p, step, group, state)

    def apply_votes(self) -> None:
        """One multiplicative nudge per group from the votes of all its tensors."""
        for index, group in enumerate(self.param_groups):
            if self._votes[index] is None:
                continue
            numerator, denominator = self._votes[index]
            factor = torch.exp((numerator / denominator.clamp(min=1e-30)).clamp(-1.0, 1.0))
            for p in group["params"]:
                state = self.state.get(p)
                if state:
                    state["lr"].mul_(factor.to(state["lr"].device)).clamp_(group["min_lr"], group["max_lr"])
            self._votes[index] = None

    @torch.no_grad()
    def step(self, closure=None):
        loss = super().step(closure)
        self.apply_votes()
        return loss

    def load_state_dict(self, state_dict) -> None:
        super().load_state_dict(state_dict)
        # the base class casts state to the parameter dtype
        for group in self.param_groups:
            group.update(self.defaults)
            for p in group["params"]:
                state = self.state.get(p)
                if not state:
                    continue
                for key in ("lr", "row", "col", "second_moment", "reference"):
                    if key in state:
                        state[key] = state[key].float()
                state["sign_history"] = state["sign_history"].to(torch.uint8)
                if state["sign_history"].shape != (group["polarity_history"], (p.numel() + 7) // 8):
                    state.update(sign_history.new_state(p.numel(), group["polarity_history"], p.device))
        self._index_groups()
