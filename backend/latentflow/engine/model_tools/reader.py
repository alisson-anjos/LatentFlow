"""Weights of a ``.safetensors`` model one tensor at a time, expanded to ordinary floating point."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor

from latentflow.models.common.comfy_files import ComfyFile

_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")


def plain_name(key: str) -> str:
    for prefix in _PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


class DenseModel:
    """Use as a context manager. Layers quantized for ComfyUI come back as floating point weights."""

    def __init__(self, path: Path, device: torch.device | str = "cpu") -> None:
        """``device``: where tensors are read and quantized ones expanded (a GPU expands expert banks far faster)."""
        if path.suffix.lower() not in (".safetensors", ".sft") or not path.is_file():
            raise RuntimeError(f"Model file not found or not a safetensors file: {path}")
        self.path, self.device = path, device

    def __enter__(self) -> "DenseModel":
        self.file = ComfyFile(self.path, self.device)
        self.markers = self.file.formats
        self.metadata = {k: v for k, v in self.file.metadata.items() if k != "_quantization_metadata"}
        return self

    def __exit__(self, *error) -> None:
        del self.file

    def names(self) -> list[str]:
        """Tensor names without the quantization side tensors."""
        return sorted(self.file.names())

    def tensor(self, key: str, device: torch.device) -> Tensor:
        return self.file.tensor(key).to(device)
