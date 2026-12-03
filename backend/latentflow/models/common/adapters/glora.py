"""GLoRA (LyCORIS): one low rank change of the layer's input and one of its output: ``W (x + A x) + B x``."""

from __future__ import annotations

import math

import torch
from torch import nn

from latentflow.models.common.adapters.layer import AdapterLinear


class GLoRALinear(AdapterLinear):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, device: torch.device | None = None) -> None:
        super().__init__(base, rank, alpha, device)
        self.a1, self.a2 = self.new(base.in_features, rank), self.new(rank, base.in_features)
        self.b1, self.b2 = self.new(base.out_features, rank), self.new(rank, base.in_features)
        nn.init.kaiming_uniform_(self.a1, a=math.sqrt(5))  # a2 and b1 stay zero
        nn.init.kaiming_uniform_(self.b2, a=math.sqrt(5))

    def delta_weight(self) -> torch.Tensor:
        return (self.base.weight.float() @ self.a1 @ self.a2 + self.b1 @ self.b2) * self.scale

    def adapted(self, x: torch.Tensor) -> torch.Tensor:
        wide = x.float()
        moved = wide + ((wide @ self.a2.t()) @ self.a1.t()) * self.scale
        added = ((wide @ self.b2.t()) @ self.b1.t()) * self.scale
        return self.base(moved.to(x.dtype)) + added.to(x.dtype)

    def tensors(self) -> dict[str, str]:
        return {f"{name}.weight": name for name in ("a1", "a2", "b1", "b2")}
