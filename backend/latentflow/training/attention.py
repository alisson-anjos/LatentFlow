"""PyTorch attention kernel selection, TF32 toggle, and regional torch.compile for training/sampling."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch


def sdpa_context(backend: str, fallback_to_sdpa: bool = True):
    """Return a context manager selecting the requested PyTorch SDPA kernel.

    ``sdpa_flash`` and ``sdpa_efficient`` prioritize the requested kernel and keep
    fallback backends available so layers whose head_dim exceeds Flash limits
    (for example VAE middle attention with head_dim == 512) do not crash.
    """
    choice = str(backend or "auto").strip().lower()
    if choice == "auto":
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if choice == "sdpa_math":
        return sdpa_kernel([SDPBackend.MATH])
    if choice == "sdpa_flash":
        return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], set_priority=True)
    if choice == "sdpa_efficient":
        return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], set_priority=True)
    if choice in ("flash_attn_2", "flash_attn_3", "sage_attn", "xformers"):
        if fallback_to_sdpa:
            return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], set_priority=True)
        raise RuntimeError(
            f"Attention kernel '{choice}' is not wired into the native PyTorch trainer yet; "
            "enable 'Safe Fallback to PyTorch SDPA' or select 'sdpa_flash' / 'sdpa_efficient' / 'auto'."
        )
    raise ValueError(f"Unknown attention backend: {backend}")


def apply_tf32(enabled: bool, device: torch.device) -> bool:
    """Apply TF32 matmul/cuDNN preference on CUDA devices."""
    if device.type != "cuda":
        return False
    torch.backends.cuda.matmul.allow_tf32 = bool(enabled)
    torch.backends.cudnn.allow_tf32 = bool(enabled)
    return bool(enabled)


_BLOCK_LIST_ATTRS = ("double_blocks", "single_blocks", "blocks", "transformer_blocks", "layers")


def compile_transformer_blocks(transformer: torch.nn.Module, mode: str = "default") -> int:
    """Regionally compile repeated transformer blocks with torch.compile.

    Compiling individual blocks keeps compile time short and avoids recompilation
    across outer model scaffolding.
    """
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile is not available in this PyTorch build.")
    compiled = 0
    for attr in _BLOCK_LIST_ATTRS:
        block_list = getattr(transformer, attr, None)
        if isinstance(block_list, torch.nn.ModuleList) and len(block_list) > 0:
            for idx in range(len(block_list)):
                block_list[idx] = torch.compile(block_list[idx], mode=mode)
                compiled += 1
    return compiled


def apply_kernel_config(
    transformer: torch.nn.Module,
    kernel_cfg: dict[str, Any],
    device: torch.device,
) -> list[str]:
    """Apply TF32 and optional regional torch.compile from the Kernel Accelerator node.

    Returns human-readable log lines describing what was applied.
    """
    if not kernel_cfg:
        return []
    notes: list[str] = []
    if "enable_tf32" in kernel_cfg and device.type == "cuda":
        tf32 = apply_tf32(bool(kernel_cfg.get("enable_tf32", True)), device)
        notes.append(f"TF32={'on' if tf32 else 'off'}")
    backend = str(kernel_cfg.get("attention_backend", "auto") or "auto")
    fallback = bool(kernel_cfg.get("fallback_to_sdpa", True))
    if backend != "auto":
        # Validate eagerly before training starts.
        sdpa_context(backend, fallback_to_sdpa=fallback)
        if backend in ("flash_attn_2", "flash_attn_3", "sage_attn", "xformers") and fallback:
            notes.append(f"attention={backend} (fallback->sdpa_flash)")
        else:
            notes.append(f"attention={backend}")
    if bool(kernel_cfg.get("enable_torch_compile", False)):
        if getattr(transformer, "block_runner", None) is not None:
            notes.append("torch.compile skipped (incompatible with block swap / block parallel)")
        else:
            mode = str(kernel_cfg.get("compile_mode", "default") or "default")
            count = compile_transformer_blocks(transformer, mode=mode)
            notes.append(f"regional torch.compile({mode}) on {count} blocks")
    return notes
