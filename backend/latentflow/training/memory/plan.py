"""Turns the Generative Backbone's memory settings into actions on a freshly loaded transformer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import nn

from latentflow.training.memory.block_swap import BlockSwapper, move_frozen
from latentflow.training.memory.quantize import QUANTIZATIONS, quantize_linear

NO_QUANTIZATION = ("", "none", "none (bf16)", "bf16")
SWAPPING = ("block_swap_cpu", "layer_offload_pinned", "sequential_cpu_offload")
OFFLOADS = ("", "none", *SWAPPING)


@dataclass(frozen=True)
class MemoryPlan:
    quantization: str | None = None
    swapped_blocks: int = 0  # -1 means every block
    pinned: bool = False

    @property
    def active(self) -> bool:
        return bool(self.quantization or self.swapped_blocks)


def _published_int8(params: dict[str, Any]) -> bool:
    quant = params.get("quantization")
    arch = str(params.get("architecture", ""))
    if quant == "int8convrot" and arch.startswith(("MiniMax-H3", "LTX-2.5")):
        return True
    if arch.startswith("MAGI-2"):  # its files are always quantized, and say how
        return True
    return False


def unsupported_memory(params: dict[str, Any]) -> list[str]:
    found = []
    quantization = str(params.get("quantization", "") or "")
    if quantization not in NO_QUANTIZATION and quantization not in QUANTIZATIONS and not _published_int8(params):
        found.append(f"'{quantization}' quantization (pick none, {', '.join(QUANTIZATIONS)})")
    offload = str(params.get("offload_strategy", "") or "")
    if offload not in OFFLOADS:
        found.append(f"'{offload}' offloading (pick none or block_swap_cpu)")
    return found


def memory_plan_from(params: dict[str, Any]) -> MemoryPlan:
    problems = unsupported_memory(params)
    if problems:
        raise RuntimeError(f"Not supported yet: {'; '.join(problems)}.")
    quantization = str(params.get("quantization", "") or "")
    if _published_int8(params):
        quantization = ""  # the checkpoint already holds int8 ConvRot weights
    offload = str(params.get("offload_strategy", "") or "")
    swapped = 0
    if offload == "sequential_cpu_offload":
        swapped = -1
    elif offload in SWAPPING:
        swapped = max(0, int(params.get("block_swap_layers", 0) or 0))
    return MemoryPlan(None if quantization in NO_QUANTIZATION else quantization, swapped, offload == "layer_offload_pinned")


def apply_memory_plan(model: nn.Module, blocks: Sequence[nn.Module], plan: MemoryPlan, device: torch.device) -> BlockSwapper | None:
    """``model`` arrives on the CPU. Linear layers inside ``blocks`` are quantized one at a time, so the full
    precision model never has to fit on the GPU."""
    count = len(blocks) if plan.swapped_blocks < 0 else min(plan.swapped_blocks, len(blocks))
    swapped = list(blocks)[len(blocks) - count:]
    inside_swapped = {id(m) for block in swapped for m in block.modules()}
    if plan.quantization:
        for block in blocks:
            for owner in list(block.modules()):
                for name, child in list(owner.named_children()):
                    if type(child) is nn.Linear:
                        target = torch.device("cpu") if id(child) in inside_swapped else device
                        # compressing on the GPU is much faster than on the CPU
                        replacement = quantize_linear(child, plan.quantization, device)
                        move_frozen(replacement, target)
                        setattr(owner, name, replacement)
    for name, child in model.named_children():
        children = list(child) if isinstance(child, nn.ModuleList) else [child]
        for module in children:
            if all(module is not s for s in swapped):
                module.to(device)
    # tensors held by the model itself, outside every child (MiniMax-H3's time curve `adaln_t_table`): left on
    # the CPU they meet indices on the GPU in the first step
    for name, param in list(model.named_parameters(recurse=False)):
        setattr(model, name, nn.Parameter(param.detach().to(device), requires_grad=param.requires_grad))
    for name, buffer in list(model.named_buffers(recurse=False)):
        setattr(model, name, buffer.to(device))
    return BlockSwapper(swapped, device, plan.pinned) if swapped else None
