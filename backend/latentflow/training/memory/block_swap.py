"""Block swapping: the frozen weights of some transformer blocks wait in system RAM and visit the GPU only while
their block runs. Trainable parameters never move. Needs gradient checkpointing to save memory in training."""

from __future__ import annotations

from typing import Any, Iterable

import torch
from torch import nn
from torch.func import functional_call


def move_frozen(module: nn.Module, device: torch.device) -> None:
    for parameter in module.parameters():
        if not parameter.requires_grad:
            parameter.data = parameter.data.to(device, non_blocking=True)
    for owner in module.modules():
        for name, buffer in owner._buffers.items():
            if buffer is not None:
                owner._buffers[name] = buffer.to(device, non_blocking=True)


def pin(module: nn.Module) -> None:
    """Page-locked system memory makes the copies to the GPU faster (and asynchronous)."""
    for parameter in module.parameters():
        if not parameter.requires_grad and parameter.device.type == "cpu":
            parameter.data = parameter.data.pin_memory()
    for owner in module.modules():
        for name, buffer in owner._buffers.items():
            if buffer is not None and buffer.device.type == "cpu":
                owner._buffers[name] = buffer.pin_memory()


class BlockSwapper:
    def __init__(self, blocks: Iterable[nn.Module], device: torch.device, pinned: bool = False) -> None:
        self.device = device
        blocks = list(blocks)
        self.blocks = {id(block) for block in blocks}
        if pinned and device.type == "cuda":
            for block in blocks:
                pin(block)

    def run(self, block: nn.Module, *args: Any) -> Any:
        """Call the block on temporary GPU copies of its frozen tensors. The module itself is never changed, so
        autograd keeps exactly the copies it needs and they are released after the block's backward pass."""
        if id(block) not in self.blocks:
            return block(*args)
        copies = {name: p.to(self.device, non_blocking=True) for name, p in block.named_parameters() if not p.requires_grad}
        copies.update({name: b.to(self.device, non_blocking=True) for name, b in block.named_buffers()})
        return functional_call(block, copies, args)
