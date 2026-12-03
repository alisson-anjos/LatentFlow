"""Frozen vision backbones used by perceptual losses, written in plain PyTorch."""

from latentflow.models.vision.registry import BACKBONES, load_backbone

__all__ = ["BACKBONES", "load_backbone"]
