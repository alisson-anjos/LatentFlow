"""Keep transformer blocks resident on distinct GPUs, preserving autograd across transfers."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import fields, is_dataclass
from typing import Sequence

import torch
from torch import nn

from latentflow.training.memory.block_swap import move_frozen
from latentflow.training.memory.plan import MemoryPlan
from latentflow.training.memory.quantize import quantize_linear


def move_tree(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(move_tree(item, device) for item in value)
    if isinstance(value, list):
        return [move_tree(item, device) for item in value]
    if isinstance(value, dict):
        return {key: move_tree(item, device) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        updates = {f.name: move_tree(getattr(value, f.name), device) for f in fields(value)}
        return type(value)(**updates)
    return value


def _first_tensor_device(value) -> torch.device | None:
    if isinstance(value, torch.Tensor):
        return value.device
    if isinstance(value, (tuple, list)):
        for item in value:
            found = _first_tensor_device(item)
            if found is not None:
                return found
    elif isinstance(value, dict):
        for item in value.values():
            found = _first_tensor_device(item)
            if found is not None:
                return found
    elif is_dataclass(value) and not isinstance(value, type):
        for f in fields(value):
            found = _first_tensor_device(getattr(value, f.name))
            if found is not None:
                return found
    return None


class BlockDevices:
    """Block model parallelism. This is sequential execution, not pipeline scheduling.

    Inputs and results return to the primary device between calls. This preserves
    existing model contracts and checkpoint recomputation without replicating weights.
    """

    def __init__(
        self,
        blocks: Sequence[nn.Module],
        devices: Sequence[torch.device],
        compute_dtype: torch.dtype = torch.bfloat16,
        move_blocks: bool = True,
    ) -> None:
        if len(devices) < 2 or not blocks:
            raise ValueError("Block distribution requires blocks and at least two devices.")
        if len(devices) > len(blocks):
            raise ValueError("There must be at least one transformer block per device.")
        self.primary = torch.device(devices[0])
        self.compute_dtype = compute_dtype
        self.placement: dict[int, torch.device] = {}
        for index, block in enumerate(blocks):
            device = torch.device(devices[min(index * len(devices) // len(blocks), len(devices) - 1)])
            if move_blocks:
                block.to(device)
            self.placement[id(block)] = device

    def run(self, block: nn.Module, *args):
        device = self.placement[id(block)]
        original = _first_tensor_device(args) or self.primary
        dev_ctx = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
        autocast_on = device.type == "cuda" and self.compute_dtype in (torch.float16, torch.bfloat16)
        with dev_ctx:
            with torch.autocast(device.type, dtype=self.compute_dtype, enabled=autocast_on):
                result = block(*move_tree(args, device))
        return move_tree(result, original)


def place_blocks_across_devices(
    model: nn.Module,
    blocks: Sequence[nn.Module],
    devices: Sequence[torch.device],
    plan: MemoryPlan,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> BlockDevices:
    """Distribute transformer blocks across ``devices`` with optional per-block quantization.

    Non-block scaffolding modules and direct top-level parameters/buffers (such as
    ``adaln_t_table`` on MiniMax-H3) are placed on ``devices[0]``.
    """
    if plan.swapped_blocks != 0:
        raise RuntimeError(
            "Block parallel training cannot be combined with CPU block swapping "
            "(set block_swap_layers = 0 / offload_strategy = none)."
        )
    if len(devices) < 2 or not blocks:
        raise ValueError("Block distribution requires blocks and at least two devices.")
    if len(devices) > len(blocks):
        raise ValueError("There must be at least one transformer block per device.")

    primary = torch.device(devices[0])
    block_ids = {id(b) for b in blocks}

    for p_name, param in list(model._parameters.items()):
        if param is not None:
            model._parameters[p_name] = nn.Parameter(param.data.to(primary), requires_grad=param.requires_grad)
    for b_name, buf in list(model._buffers.items()):
        if buf is not None:
            model._buffers[b_name] = buf.to(primary)

    for child in model.children():
        if isinstance(child, nn.ModuleList):
            for item in child:
                if id(item) not in block_ids:
                    item.to(primary)
        elif id(child) not in block_ids:
            child.to(primary)

    for index, block in enumerate(blocks):
        target = torch.device(devices[min(index * len(devices) // len(blocks), len(devices) - 1)])
        if plan.quantization:
            for owner in list(block.modules()):
                for name, child in list(owner.named_children()):
                    if type(child) is nn.Linear:
                        replacement = quantize_linear(child, plan.quantization, target)
                        move_frozen(replacement, target)
                        setattr(owner, name, replacement)
            for mod in block.modules():
                for p_name, param in list(mod._parameters.items()):
                    if param is not None and param.device != target:
                        mod._parameters[p_name] = nn.Parameter(param.data.to(target), requires_grad=param.requires_grad)
                for b_name, buf in list(mod._buffers.items()):
                    if buf is not None and buf.device != target:
                        mod._buffers[b_name] = buf.to(target)
        else:
            block.to(target)

    return BlockDevices(blocks, devices, compute_dtype=compute_dtype, move_blocks=False)
