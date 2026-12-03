"""LoKr (LyCORIS): the weight change is a Kronecker product of a small and a larger matrix.

``factor`` sizes the small one (-1: as square as the layer allows). The larger one is kept full unless ``rank`` is
small enough for a low rank pair to save weights; alpha only acts on such a pair, as in ComfyUI.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from latentflow.models.common.adapters.layer import AdapterLinear


def split(size: int, factor: int) -> tuple[int, int]:
    """``size = small * large`` with ``small`` the largest divisor up to ``factor`` (or up to the square root)."""
    limit = factor if factor > 0 else math.isqrt(size)
    small = next(d for d in range(min(limit, size), 0, -1) if size % d == 0)
    return small, size // small


class LoKrLinear(AdapterLinear):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, factor: int = -1, decompose_both: bool = False,
                 device: torch.device | None = None) -> None:
        super().__init__(base, rank, alpha, device)
        (out1, out2), (in1, in2) = split(base.out_features, factor), split(base.in_features, factor)
        self.low_w1 = decompose_both and rank < max(out1, in1) / 2
        self.low_w2 = rank < max(out2, in2) / 2
        if self.low_w1:
            self.lokr_w1_a, self.lokr_w1_b = self.new(out1, rank), self.new(rank, in1)
            first = (self.lokr_w1_a, self.lokr_w1_b)
        else:
            self.lokr_w1 = self.new(out1, in1)
            first = (self.lokr_w1,)
        for p in first:
            nn.init.kaiming_uniform_(p, a=math.sqrt(5))
        if self.low_w2:
            self.lokr_w2_a, self.lokr_w2_b = self.new(out2, rank), self.new(rank, in2)
            nn.init.kaiming_uniform_(self.lokr_w2_b, a=math.sqrt(5))
        else:
            self.lokr_w2 = self.new(out2, in2)

    @property
    def scale(self) -> float:
        return self.alpha / self.rank if (self.low_w1 or self.low_w2) else 1.0

    def factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        w1 = self.lokr_w1_a @ self.lokr_w1_b if self.low_w1 else self.lokr_w1
        w2 = self.lokr_w2_a @ self.lokr_w2_b if self.low_w2 else self.lokr_w2
        return w1, w2

    def delta_weight(self) -> torch.Tensor:
        return torch.kron(*self.factors()) * self.scale

    def delta_output(self, x: torch.Tensor) -> torch.Tensor:
        w1, w2 = self.factors()  # applied factor by factor, without building the full matrix
        grid = x.reshape(*x.shape[:-1], w1.shape[1], w2.shape[1])
        out = w1 @ (grid @ w2.t())
        return out.reshape(*x.shape[:-1], w1.shape[0] * w2.shape[0]) * self.scale

    def tensors(self) -> dict[str, str]:
        names = (("lokr_w1_a", "lokr_w1_b") if self.low_w1 else ("lokr_w1",)) + (("lokr_w2_a", "lokr_w2_b") if self.low_w2 else ("lokr_w2",))
        return {name: name for name in names}
