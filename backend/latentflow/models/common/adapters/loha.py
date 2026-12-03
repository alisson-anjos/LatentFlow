"""LoHa (LyCORIS): the element-wise product of two low rank products, so a higher effective rank per parameter."""

from __future__ import annotations

import torch
from torch import nn

from latentflow.models.common.adapters.layer import AdapterLinear


class LoHaLinear(AdapterLinear):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, device: torch.device | None = None) -> None:
        super().__init__(base, rank, alpha, device)
        self.hada_w1_a, self.hada_w1_b = self.new(base.out_features, rank), self.new(rank, base.in_features)
        self.hada_w2_a, self.hada_w2_b = self.new(base.out_features, rank), self.new(rank, base.in_features)
        for p in (self.hada_w1_a, self.hada_w1_b, self.hada_w2_b):  # w2_a stays zero: the change starts at nothing
            nn.init.normal_(p, std=0.1)

    def delta_weight(self) -> torch.Tensor:
        return (self.hada_w1_a @ self.hada_w1_b) * (self.hada_w2_a @ self.hada_w2_b) * self.scale

    def tensors(self) -> dict[str, str]:
        return {name: name for name in ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b")}
