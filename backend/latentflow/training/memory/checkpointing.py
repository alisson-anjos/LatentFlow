"""Full, partial, and auto gradient checkpointing configuration across pure-PyTorch backbones."""

from __future__ import annotations

import torch
from torch import nn


def _block_containers(model: nn.Module) -> list[nn.ModuleList]:
    containers: list[nn.ModuleList] = []
    for attr in ("double_blocks", "single_blocks", "blocks", "transformer_blocks", "layers"):
        candidate = getattr(model, attr, None)
        if isinstance(candidate, nn.ModuleList) and len(candidate) > 0:
            containers.append(candidate)
    return containers


def total_transformer_blocks(model: nn.Module) -> int:
    """Count checkpointable transformer blocks across single or dual-stream block lists."""
    return sum(len(container) for container in _block_containers(model))


def estimate_model_bytes(model: nn.Module) -> int:
    """Estimate memory footprint (bytes) of all parameters and buffers in ``model``."""
    total = 0
    seen: set[int] = set()
    for tensor in (*model.parameters(), *model.buffers()):
        ident = id(tensor)
        if ident in seen:
            continue
        seen.add(ident)
        total += tensor.numel() * tensor.element_size()
    return total


#: headroom after the weights that "auto" asks for before dropping checkpointing, for one 1024 x 1024 image
ACTIVATIONS_GB = 48.0


def training_load(resolution: int, frames: int = 1, batch: int = 1) -> float:
    """Size of a training sample relative to one 1024 x 1024 image."""
    return (resolution / 1024) ** 2 * max(1.0, frames / 8) * max(1, batch)


def resolve_checkpoint_blocks(
    model: nn.Module,
    total_blocks: int,
    enabled: bool,
    mode: str,
    device: torch.device,
    num_gpus: int = 1,
    load: float = 1.0,
) -> tuple[int, str]:
    """Decide how many leading transformer blocks should use gradient checkpointing.

    Modes:
    - ``full``: checkpoint every block (maximum VRAM savings).
    - ``partial_50``: checkpoint the first 50% of blocks.
    - ``partial_25``: checkpoint the first 25% of blocks.
    - ``auto``: disable or reduce checkpointing when CUDA VRAM headroom allows.
    """
    if not enabled or total_blocks <= 0:
        return 0, "off"

    clean_mode = str(mode or "full").strip().lower()
    if clean_mode == "partial_50":
        return total_blocks // 2, "partial_50"
    if clean_mode == "partial_25":
        return total_blocks // 4, "partial_25"
    if clean_mode == "auto":
        if device.type != "cuda" or not torch.cuda.is_available():
            return total_blocks, "auto->full"
        props = torch.cuda.get_device_properties(device)
        total_gpu_gb = props.total_memory / (1024**3)
        model_per_gpu_gb = (estimate_model_bytes(model) / (1024**3)) / max(1, num_gpus)
        free_est_gb = total_gpu_gb - model_per_gpu_gb
        # Without checkpointing every block keeps its activations, and they grow with the pictures trained on
        # (``load`` is 1 for one 1024 x 1024 image). MOSS-Image at 1024 with decoded losses ran out of 44 GB.
        needed = max(8.0, ACTIVATIONS_GB * load)
        if free_est_gb >= needed:
            return 0, "auto->off"
        if free_est_gb >= 0.75 * needed:
            return total_blocks // 2, "auto->partial_50"
        return total_blocks, "auto->full"
    return total_blocks, "full"


def configure_gradient_checkpointing(
    model: nn.Module,
    enabled: bool,
    mode: str,
    device: torch.device,
    num_gpus: int = 1,
    load: float = 1.0,
) -> tuple[int, int, str]:
    """Apply resolved gradient checkpointing block count onto ``model``."""
    total_blocks = total_transformer_blocks(model)
    ckpt_blocks, resolved = resolve_checkpoint_blocks(model, total_blocks, enabled, mode, device, num_gpus, load)
    model.gradient_checkpointing = bool(ckpt_blocks > 0)
    model.gradient_checkpoint_blocks = ckpt_blocks
    return ckpt_blocks, total_blocks, resolved
