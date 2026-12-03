"""Full difference (LyCORIS "full"): the whole change of each targeted weight. Large: aim it at a few blocks."""

from __future__ import annotations

import torch
from torch import nn

from latentflow.models.common.adapters.layer import AdapterLinear


class FullDiffLinear(AdapterLinear):
    saves_alpha = False

    def __init__(self, base: nn.Linear, rank: int, alpha: float, device: torch.device | None = None) -> None:
        super().__init__(base, rank, alpha, device)
        self.diff = self.new(base.out_features, base.in_features)

    def delta_weight(self) -> torch.Tensor:
        return self.diff

    def tensors(self) -> dict[str, str]:
        return {"diff": "diff"}
