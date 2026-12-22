"""Hardware-aware Attention & Kernel Accelerator runtime for LatentFlow.

Detects available compiled kernels (FlashAttention-2/3, SageAttention, xFormers,
Triton/torch.compile) and GPU Compute Capability (sm_80/86/89/90/120), applies
safe PyTorch SDPA / TF32 settings, and falls back gracefully when a machine does
not have a compiled kernel wheel installed.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class KernelPlan:
    requested: str
    resolved: str
    gpu_name: str
    sm_version: str
    tf32_enabled: bool
    torch_compile: bool
    compile_mode: str
    warnings: list[str]


def probe_installed_kernels() -> dict[str, Any]:
    """Inspect installed GPU acceleration libraries and CUDA SM version."""
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    if has_cuda:
        maj, mn = torch.cuda.get_device_capability(0)
        sm = f"sm_{maj}{mn}"
        sm_num = maj * 10 + mn
    else:
        sm = "cpu"
        sm_num = 0

    return {
        "has_cuda": has_cuda,
        "gpu_name": gpu_name,
        "sm": sm,
        "sm_num": sm_num,
        "flash_attn_2": importlib.util.find_spec("flash_attn") is not None,
        "flash_attn_3": importlib.util.find_spec("flash_attn_interface") is not None,
        "sage_attn": importlib.util.find_spec("sageattention") is not None,
        "xformers": importlib.util.find_spec("xformers") is not None,
        "triton": importlib.util.find_spec("triton") is not None,
    }


def resolve_and_apply_kernels(params: dict[str, Any] | None = None, for_training: bool = True) -> KernelPlan:
    """Resolve the active attention backend, apply TF32 / SDPA flags, and return diagnostics."""
    cfg = params or {}
    requested = str(cfg.get("attention_backend", "auto")).strip().lower()
    enable_tf32 = bool(cfg.get("enable_tf32", True))
    enable_compile = bool(cfg.get("enable_torch_compile", False))
    compile_mode = str(cfg.get("compile_mode", "default"))
    allow_fallback = bool(cfg.get("fallback_to_sdpa", True))

    info = probe_installed_kernels()
    warnings: list[str] = []

    if info["has_cuda"] and info["sm_num"] >= 80:
        torch.backends.cuda.matmul.allow_tf32 = enable_tf32
        torch.backends.cudnn.allow_tf32 = enable_tf32
    else:
        enable_tf32 = False

    if not info["has_cuda"]:
        resolved = "sdpa_math"
    elif info["sm_num"] < 80:
        resolved = "sdpa_math"
    else:
        resolved = "sdpa_flash"

    if requested == "auto":
        if not info["has_cuda"]:
            resolved = "sdpa_math"
        elif info["sm_num"] < 80:
            resolved = "sdpa_math"
            warnings.append(
                f"Pre-Ampere GPU detected ({info['sm']}); disabling TF32/FlashAttention and using PyTorch SDPA math/mem-efficient backend."
            )
        elif info["flash_attn_3"] and info["sm_num"] >= 90:
            resolved = "flash_attn_3"
        elif info["flash_attn_2"] and info["sm_num"] >= 80:
            resolved = "flash_attn_2"
        else:
            resolved = "sdpa_flash"
    elif requested == "flash_attn_3":
        if info["flash_attn_3"] and info["sm_num"] >= 90:
            resolved = "flash_attn_3"
        else:
            msg = f"FlashAttention-3 requires Hopper/Blackwell (sm>=90) + compiled wheel (detected {info['sm']})."
            if not allow_fallback:
                raise RuntimeError(msg)
            warnings.append(f"{msg} Falling back to {'PyTorch SDPA Flash' if info['sm_num'] >= 80 else 'PyTorch SDPA math'}.")
    elif requested == "flash_attn_2":
        if info["flash_attn_2"] and info["sm_num"] >= 80:
            resolved = "flash_attn_2"
        else:
            msg = f"flash-attn not compiled/installed on this machine ({info['sm']}). Install: pip install flash-attn --no-build-isolation."
            if not allow_fallback:
                raise RuntimeError(msg)
            warnings.append(f"{msg} Falling back to {'PyTorch SDPA Flash' if info['sm_num'] >= 80 else 'PyTorch SDPA math'}.")
    elif requested == "sage_attn":
        if for_training:
            warnings.append(
                "SageAttention is optimized for quantized forward/inference (no full backward grad kernel); using PyTorch SDPA Flash for training backward pass."
            )
            resolved = "sdpa_flash" if (info["has_cuda"] and info["sm_num"] >= 80) else "sdpa_math"
        elif info["sage_attn"]:
            resolved = "sage_attn"
        else:
            msg = "sageattention package not installed on this machine. Install: pip install sageattention."
            if not allow_fallback:
                raise RuntimeError(msg)
            warnings.append(f"{msg} Falling back to {'PyTorch SDPA Flash' if info['sm_num'] >= 80 else 'PyTorch SDPA math'}.")
    elif requested == "xformers":
        if info["xformers"]:
            resolved = "xformers"
        else:
            msg = "xformers not installed on this machine."
            if not allow_fallback:
                raise RuntimeError(msg)
            warnings.append(f"{msg} Falling back to {'PyTorch SDPA Flash' if info['sm_num'] >= 80 else 'PyTorch SDPA math'}.")
    elif requested in ("sdpa_flash", "sdpa_math"):
        if requested == "sdpa_flash" and info["has_cuda"] and info["sm_num"] < 80:
            resolved = "sdpa_math"
            warnings.append(
                f"SDPA FlashAttention requires Ampere+ (sm>=80); detected {info['sm']}. Falling back to PyTorch SDPA math."
            )
        else:
            resolved = requested

    # Configure PyTorch native SDPA backend switches cleanly
    if info["has_cuda"] and hasattr(torch.backends.cuda, "enable_flash_sdp"):
        if resolved == "sdpa_math":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        else:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(True)

    if enable_compile and not info["triton"] and info["has_cuda"]:
        warnings.append("torch.compile requested but Triton is not installed; disabling torch.compile.")
        enable_compile = False

    return KernelPlan(
        requested=requested,
        resolved=resolved,
        gpu_name=info["gpu_name"],
        sm_version=info["sm"],
        tf32_enabled=enable_tf32,
        torch_compile=enable_compile,
        compile_mode=compile_mode,
        warnings=warnings,
    )
