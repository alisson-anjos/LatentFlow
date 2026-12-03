"""Fitting a text encoder into a small GPU: compressed weights and, if wanted, one layer on the GPU at a time."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from latentflow.training.memory.block_swap import BlockSwapper
from latentflow.training.memory.plan import MemoryPlan, apply_memory_plan

#: 'Precision / Quant' of the Text Encoder node -> weight compression
_COMPRESSION = {"fp8": "fp8_e4m3", "nf4": "nf4 (QLoRA)"}


def encoder_plan(params: dict[str, Any]) -> MemoryPlan:
    quantization = _COMPRESSION.get(str(params.get("quantization", "")))
    return MemoryPlan(quantization, -1 if params.get("layer_offload") else 0)


class _Swapped(nn.Module):
    """A layer that lives in system memory and visits the GPU for its own forward pass."""

    def __init__(self, layer: nn.Module, swapper: BlockSwapper) -> None:
        super().__init__()
        self.layer = layer
        self._swapper = swapper

    def forward(self, *args: Any) -> Any:
        return self._swapper.run(self.layer, *args)


def place_encoder(model: nn.Module, layers: nn.ModuleList, plan: MemoryPlan, device: torch.device) -> nn.Module:
    """``model`` arrives on the CPU and leaves arranged as ``plan`` says; ``layers`` is its repeated part."""
    model.requires_grad_(False)
    swapper = apply_memory_plan(model, list(layers), plan, device)
    if swapper:
        for index in range(len(layers)):
            if id(layers[index]) in swapper.blocks:
                layers[index] = _Swapped(layers[index], swapper)
    return model
