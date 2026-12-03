"""Feature space distance between the decoded prediction and the decoded target."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from latentflow.core.types import GraphNode
from latentflow.models.vision import load_backbone
from latentflow.models.vision.layers import selected_layers
from latentflow.training.aux_losses.base import AuxLoss, StepView

#: longest side the pictures are reduced to before they enter a backbone
SIDE = 512


def feature_distance(a: Tensor, b: Tensor, metric: str) -> Tensor:
    a, b = a.float(), b.float()
    if metric == "cosine":
        return (1.0 - F.cosine_similarity(a, b, dim=-1)).mean()
    if metric == "l2_mse":
        return F.mse_loss(a, b)
    if metric == "smooth_l1":
        return F.smooth_l1_loss(a, b)
    raise RuntimeError(f"Unknown distance metric '{metric}'.")


def fit(pixels: Tensor, patch: int, fixed: int | None) -> Tensor:
    """Resize so that both sides are whole patches (or the model's fixed input size)."""
    height, width = pixels.shape[-2:]
    if fixed:
        size = (fixed, fixed)
    else:
        scale = min(1.0, SIDE / max(height, width))
        size = tuple(max(1, round(side * scale / patch)) * patch for side in (height, width))
    return F.interpolate(pixels.float(), size=size, mode="bilinear", align_corners=False, antialias=True)


class PerceptualLoss(AuxLoss):
    color = "#a78bfa"

    def __init__(self, node: GraphNode) -> None:
        super().__init__(node)
        self.name = str(self.params.get("backbone", "DINOv3-ViT-L/16"))
        self.label = f"Perceptual ({self.name})"
        self.model = None

    def load(self, device: torch.device, dtype: torch.dtype) -> None:
        self.dtype = dtype
        self.model = load_backbone(self.name, device, dtype)

    def _features(self, pixels: Tensor) -> list[Tensor]:
        model = self.model
        unit = fit(pixels, model.patch_size, getattr(model, "fixed_size", None)).clamp(-1, 1) * 0.5 + 0.5
        mean = unit.new_tensor(model.mean).view(1, 3, 1, 1)
        std = unit.new_tensor(model.std).view(1, 3, 1, 1)
        mode = str(self.params.get("feature_layers", "multi_scale"))
        depth = model.config.depth
        layers = selected_layers(depth) if mode == "multi_scale" else [depth - 1]
        with torch.autocast(unit.device.type, dtype=self.dtype, enabled=unit.device.type == "cuda"):
            outputs = model(((unit - mean) / std).to(self.dtype), layers)
        if mode == "final_cls":
            return [outputs[-1][0]]
        tokens = [patches for _, patches in outputs]
        return tokens + [outputs[-1][0]] if mode == "multi_scale" else tokens

    def compare(self, view: StepView) -> Tensor:
        predicted, target = view.predicted_pixels(), view.target_pixels()
        if self.name.startswith("LPIPS"):
            a, b = (fit(x, 16, None).clamp(-1, 1).to(self.dtype) for x in (predicted, target))
            with torch.autocast(a.device.type, dtype=self.dtype, enabled=a.device.type == "cuda"):
                return self.model(a, b).float()
        metric = str(self.params.get("distance_metric", "cosine"))
        with torch.no_grad():
            wanted = self._features(target)
        pairs = zip(self._features(predicted), wanted)
        values = [feature_distance(a, b, metric) for a, b in pairs]
        return torch.stack(values).mean()
