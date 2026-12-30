"""IA3 (LyCORIS): a gain per input channel, so the layer's input is amplified rather than its weight changed."""

from __future__ import annotations

import torch
from torch import nn

from latentflow.models.common.adapters.layer import AdapterLinear


class IA3Linear(AdapterLinear):
    """Multiplies every input channel of the layer by a trained gain.

    IA3 changes no weight at all: what comes in is amplified instead. The gain starts at one, so the layer
    behaves like the frozen one until it is trained. A change of the input cannot be written back into a
    weight, so this adapter has no weight form.
    """

    saves_alpha = False  # a gain has no rank, and no alpha to scale it with

    def __init__(self, base: nn.Linear, rank: int, alpha: float, device: torch.device | None = None) -> None:
        super().__init__(base, rank, alpha, device)
        self.ia3_scaler = nn.Parameter(torch.ones(base.in_features, device=self.device))

    def delta_weight(self) -> torch.Tensor:
        """There is no weight change: the gain sits on the input, not on the weight."""
        return torch.zeros_like(self.base.weight, dtype=torch.float32)

    def delta_output(self, x: torch.Tensor) -> torch.Tensor:
        return x.new_zeros(*x.shape[:-1], self.base.out_features)

    def adapted(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x * self.ia3_scaler.to(x.dtype))

    def tensors(self) -> dict[str, str]:
        return {"ia3_scaler": "ia3_scaler"}
