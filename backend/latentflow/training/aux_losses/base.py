"""What every auxiliary loss sees and the rules for when it applies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from latentflow.core.types import GraphNode
from latentflow.training.aux_losses.schedule import scheduled_weight


@dataclass
class StepView:
    """One training sample at one step. Images are decoded once and shared by all losses."""

    step: int
    total_steps: int
    sigma: float
    predicted: Tensor  # the model's estimate of the clean latent (carries gradients)
    clean: Tensor
    decode: Callable[[Tensor], Tensor]  # latent -> RGB pixels in [-1, 1], differentiable
    _cache: dict[str, Tensor] = field(default_factory=dict)

    def predicted_pixels(self) -> Tensor:
        if "predicted" not in self._cache:
            latent = self.predicted
            self._cache["predicted"] = (checkpoint(self.decode, latent, use_reentrant=False)
                                        if latent.requires_grad else self.decode(latent))
        return self._cache["predicted"]

    def target_pixels(self) -> Tensor:
        """The clean latent decoded the same way, so autoencoder error is not counted against the model."""
        if "target" not in self._cache:
            with torch.no_grad():
                self._cache["target"] = self.decode(self.clean)
        return self._cache["target"]


class AuxLoss(ABC):
    label: str
    color: str

    def __init__(self, node: GraphNode) -> None:
        self.node_id = node.id
        self.params: dict[str, Any] = dict(node.params)

    def weight(self, step: int, total: int) -> float:
        p = self.params
        return scheduled_weight(str(p.get("weight_schedule", "constant")), float(p.get("loss_weight", 0.2)), step, total,
                                int(p.get("start_step", 0) or 0), int(p.get("end_step", 0) or 0))

    def applies(self, view: StepView) -> bool:
        every = max(1, int(self.params.get("apply_every_n_steps", 1) or 1))
        limit = float(self.params.get("max_timestep", 1.0) or 1.0)
        # estimates of the clean image at high noise are blurry guesses, hence the noise limit
        return view.step % every == 0 and view.sigma <= limit and self.weight(view.step, view.total_steps) > 0

    def load(self, device: torch.device, dtype: torch.dtype) -> None:
        """Fetch and build frozen helper networks."""

    @abstractmethod
    def compare(self, view: StepView) -> Tensor:
        """Unweighted loss value."""
