"""Masked loss: the main loss of every latent pixel weighted by the dataset's mask (engine/masks.py).

The weights are the mask reduced to the latent grid. The loss formula stays the user's own: it is evaluated on a
prediction moved toward the target outside the mask, so ``pred - target`` becomes ``sqrt(w) * (pred - target)`` and a
mean squared error becomes the mask weighted mean ``mean(w * (pred - target)^2)``."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from latentflow.core.types import CompiledPlan


@dataclass(frozen=True)
class MaskedLoss:
    unmasked_weight: float = 0.0
    unmasked_probability: float = 0.0
    feather_px: int = 0
    invert: bool = False
    normalize_area: bool = False

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "MaskedLoss":
        def number(name: str, default: float) -> float:
            return min(1.0, max(0.0, float(params.get(name, default) or 0.0)))

        return cls(unmasked_weight=number("unmasked_weight", 0.0), unmasked_probability=number("unmasked_probability", 0.0),
                   feather_px=max(0, int(params.get("feather_px", 0) or 0)), invert=bool(params.get("invert", False)),
                   normalize_area=bool(params.get("normalize_area", False)))

    @classmethod
    def from_plan(cls, plan: CompiledPlan) -> "MaskedLoss | None":
        """The settings of a Masked Loss node wired into the graph, or None."""
        feeding = {e.source for e in plan.edges if e.target in plan.nodes_by_id}  # its output must go somewhere
        node = next((n for node_id, n in plan.nodes_by_id.items() if n.type == "masked_loss" and node_id in feeding), None)
        return cls.from_params(node.params) if node else None

    def summary(self) -> str:
        parts = [f"outside {self.unmasked_weight:g}"]
        if self.unmasked_probability:
            parts.append(f"whole picture {self.unmasked_probability:.0%} of steps")
        if self.feather_px:
            parts.append(f"feather {self.feather_px}px")
        if self.invert:
            parts.append("inverted")
        if self.normalize_area:
            parts.append("normalized")
        return " · ".join(parts)

    def weights(self, mask: Image.Image, shape: torch.Size | tuple[int, ...]) -> torch.Tensor:
        """Per latent pixel weights for a latent of ``shape`` ([1, C, H, W] or [1, C, T, H, W]), broadcastable to it."""
        if self.feather_px:
            mask = mask.filter(ImageFilter.GaussianBlur(self.feather_px))
        grid = torch.from_numpy(np.asarray(mask.convert("L"), dtype=np.float32) / 255.0)[None, None]
        height, width = int(shape[-2]), int(shape[-1])
        grid = F.interpolate(grid, size=(height, width), mode="area")
        if self.invert:
            grid = 1.0 - grid
        grid = self.unmasked_weight + (1.0 - self.unmasked_weight) * grid
        return grid.view(1, 1, *([1] * (len(shape) - 4)), height, width)

    def skip_step(self, rng: random.Random | None = None) -> bool:
        """True when this sample trains on the whole picture."""
        return bool(self.unmasked_probability) and (rng or random).random() < self.unmasked_probability

    def view(self, pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, float]:
        """The prediction the loss formula sees, and the factor the loss is multiplied by."""
        weights = weights.to(pred.device, pred.dtype)
        moved = target + weights.sqrt() * (pred - target)
        scale = 1.0
        if self.normalize_area:
            scale = 1.0 / max(float(weights.mean()), 1e-3)
        return moved, scale
