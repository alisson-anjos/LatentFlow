"""LoRA: a low rank product. With weight decomposition this is DoRA."""

from __future__ import annotations

import math

import torch
from torch import nn

from latentflow.models.common.adapters.layer import AdapterLinear


class LoRALinear(AdapterLinear):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, use_dora: bool = False,
                 device: torch.device | None = None) -> None:
        super().__init__(base, rank, alpha, device)
        self.lora_down = self.new(rank, base.in_features)
        self.lora_up = self.new(base.out_features, rank)
        nn.init.kaiming_uniform_(self.lora_down, a=math.sqrt(5))
        if use_dora:
            self.decompose_weight()

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_up @ self.lora_down) * self.scale

    def delta_output(self, x: torch.Tensor) -> torch.Tensor:
        return ((x @ self.lora_down.t()) @ self.lora_up.t()) * self.scale

    def tensors(self) -> dict[str, str]:
        return {"lora_down.weight": "lora_down", "lora_up.weight": "lora_up"}
