"""Automagic v2.

Algorithm by Ostris, from ai-toolkit (https://github.com/ostris/ai-toolkit,
``toolkit/optimizers/automagic2.py``), MIT License, Copyright (c) 2023 Ostris, LLC.
Reimplemented here on LatentFlow's fused optimizer base.

One learning rate per tensor. It grows by ``lr_bump`` while most elements keep the sign of their
update and shrinks when they flip. Matrices use a factored (row, column) second moment.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch

from latentflow.engine.fused_optimizers.base import FusedBackwardOptimizer

MAX_START_LR = 1e-3


def _rms(t: torch.Tensor) -> torch.Tensor:
    return t.norm(2) / (t.numel() ** 0.5)


def _inverse_root(row: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
    """1 / sqrt(v) of the factored second moment v = row x col / mean(row)."""
    r = (row / row.mean(dim=-1, keepdim=True)).rsqrt().unsqueeze(-1)
    return r * col.unsqueeze(-2).rsqrt()


def _stochastic_round_to_bf16(target: torch.Tensor, value: torch.Tensor) -> None:
    """Writes fp32 values into bf16 so that tiny updates survive on average. Modifies ``value``."""
    bits = value.view(torch.int32)
    bits.add_(torch.randint_like(bits, 1 << 16)).bitwise_and_(-65536)
    target.copy_(value)


class Automagic2(FusedBackwardOptimizer):
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-6,
        min_lr: float = 1e-7,
        max_lr: float = 1e-3,
        lr_bump: float = 1e-6,
        beta2: float = 0.999,
        eps: float = 1e-30,
        clip_threshold: float = 1.0,
        weight_decay: float = 0.0,
        agreement_threshold: float = 0.5,
    ) -> None:
        if lr > MAX_START_LR:
            lr = 1e-6  # the rate is adaptive; a large start only destabilises it
        super().__init__(params, dict(lr=lr, min_lr=min_lr, max_lr=max_lr, lr_bump=lr_bump, beta2=beta2, eps=eps,
                                      clip_threshold=clip_threshold, weight_decay=weight_decay,
                                      agreement_threshold=agreement_threshold))

    def _initial_state(self, p: torch.Tensor, group: dict[str, Any]) -> dict[str, Any]:
        state = self.state[p]
        if state:
            return state
        state["step"] = 0
        state["lr"] = torch.tensor(float(group["lr"]), dtype=torch.float32, device=p.device)
        state["last_polarity"] = torch.zeros(p.shape, dtype=torch.bool, device=p.device)
        if p.dim() >= 2:
            state["row"] = torch.zeros(p.shape[:-1], dtype=torch.float32, device=p.device)
            state["col"] = torch.zeros(p.shape[:-2] + p.shape[-1:], dtype=torch.float32, device=p.device)
        else:
            state["second_moment"] = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
        return state

    def update(self, p: torch.Tensor, grad: torch.Tensor, group: dict[str, Any]) -> None:
        state = self._initial_state(p, group)
        beta2 = group["beta2"]
        squared = grad * grad + group["eps"]
        if p.dim() >= 2:
            state["row"].mul_(beta2).add_(squared.mean(dim=-1), alpha=1.0 - beta2)
            state["col"].mul_(beta2).add_(squared.mean(dim=-2), alpha=1.0 - beta2)
            step = _inverse_root(state["row"], state["col"]) * grad
        else:
            state["second_moment"].mul_(beta2).add_(squared, alpha=1.0 - beta2)
            step = state["second_moment"].rsqrt() * grad
        step.div_((_rms(step) / group["clip_threshold"]).clamp_(min=1.0))

        polarity = step > 0
        rate = state["lr"]
        if state["step"] > 0:
            agreement = (polarity == state["last_polarity"]).float().mean()
            direction = (agreement >= group["agreement_threshold"]).float() * 2.0 - 1.0
            rate.add_(direction, alpha=group["lr_bump"]).clamp_(group["min_lr"], group["max_lr"])
        state["last_polarity"] = polarity
        state["step"] += 1

        step.mul_(rate)
        if group["weight_decay"] != 0.0:
            step.add_(p.float() * rate, alpha=group["weight_decay"])
        if p.dtype == torch.bfloat16:
            _stochastic_round_to_bf16(p, p.float().sub_(step))
        else:
            p.sub_(step.to(p.dtype))

    def load_state_dict(self, state_dict) -> None:
        super().load_state_dict(state_dict)
        # the base class casts state to the parameter dtype; the rate must stay fp32
        for state in self.state.values():
            for key in ("lr", "row", "col", "second_moment"):
                if key in state:
                    state[key] = state[key].float()
