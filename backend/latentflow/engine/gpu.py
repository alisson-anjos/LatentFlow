from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any


def _read_ram_stats() -> dict[str, float]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return {"used_gb": 0.0, "total_gb": 0.0, "pct": 0.0}

    vals: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        parts = line.split(":")
        if len(parts) == 2:
            key = parts[0].strip()
            num = parts[1].strip().split()[0]
            if num.isdigit():
                vals[key] = int(num)  # kB

    total_kb = vals.get("MemTotal", 0)
    avail_kb = vals.get("MemAvailable", vals.get("MemFree", 0))
    used_kb = max(0, total_kb - avail_kb)
    total_gb = total_kb / (1024 * 1024)
    used_gb = used_kb / (1024 * 1024)
    pct = (used_kb / total_kb * 100.0) if total_kb > 0 else 0.0
    return {
        "used_gb": round(used_gb, 2),
        "total_gb": round(total_gb, 2),
        "pct": round(pct, 1),
    }


def _read_cpu_stats() -> dict[str, Any]:
    cores = os.cpu_count() or 1
    try:
        load1, _, _ = os.getloadavg()
        pct = min(100.0, round((load1 / cores) * 100.0, 1))
    except OSError:
        load1, pct = 0.0, 0.0
    return {"cores": cores, "load_1m": round(load1, 2), "pct": pct}


def _query_nvidia_smi_live() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
    except Exception:
        return []

    gpus: list[dict[str, Any]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 8:
            def _f(val: str) -> float:
                try:
                    return float(val)
                except ValueError:
                    return 0.0

            vram_used = int(_f(parts[3]))
            vram_total = max(1, int(_f(parts[4])))
            gpus.append(
                {
                    "index": int(_f(parts[0])),
                    "name": parts[1],
                    "util_pct": round(_f(parts[2]), 1),
                    "vram_used_mb": vram_used,
                    "vram_total_mb": vram_total,
                    "vram_pct": round((vram_used / vram_total) * 100.0, 1),
                    "temp_c": int(_f(parts[5])),
                    "power_w": round(_f(parts[6]), 1),
                    "power_limit_w": round(_f(parts[7]), 1),
                }
            )
    return gpus


def _query_driver_info() -> tuple[str | None, str | None]:
    """Return (driver_version, driver_cuda) parsed from ``nvidia-smi`` header."""
    try:
        out = subprocess.check_output(["nvidia-smi"], stderr=subprocess.DEVNULL, text=True, timeout=2)
    except Exception:
        return None, None
    m_drv = re.search(r"Driver Version:\s*([\d.]+)", out)
    m_cuda = re.search(r"CUDA Version:\s*(\d+\.\d+)", out)
    return (m_drv.group(1) if m_drv else None, m_cuda.group(1) if m_cuda else None)


def detect_hardware() -> dict[str, Any]:
    """Static + live hardware summary for startup and device selection."""
    live_gpus = _query_nvidia_smi_live()
    driver_version, driver_cuda = _query_driver_info() if live_gpus else (None, None)
    torch_available = False
    cuda_available = False
    torch_version = None
    torch_cuda = None
    gpu_arch = None
    bf16_supported = False
    fp8_supported = False
    mps_available = False
    cuda_error = None

    try:
        import torch

        torch_available = True
        torch_version = torch.__version__
        torch_cuda = getattr(torch.version, "cuda", None)
        mps_backend = getattr(torch.backends, "mps", None)
        mps_available = bool(mps_backend is not None and mps_backend.is_available())
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            maj, mn = torch.cuda.get_device_capability(0)
            gpu_arch = f"sm_{maj}{mn}"
            bf16_supported = bool(torch.cuda.is_bf16_supported())
            fp8_supported = (maj * 10 + mn) >= 89
        elif live_gpus:
            try:
                torch.cuda.init()
            except Exception as exc:
                cuda_error = repr(exc)
    except ImportError:
        pass

    return {
        "gpu_count": len(live_gpus),
        "gpus": live_gpus,
        "driver_version": driver_version,
        "driver_cuda": driver_cuda,
        "torch_available": torch_available,
        "torch_version": torch_version,
        "torch_cuda": torch_cuda,
        "cuda_available": cuda_available,
        "cuda_mismatch": bool(live_gpus and not cuda_available),
        "cuda_error": cuda_error,
        "gpu_arch": gpu_arch,
        "bf16_supported": bf16_supported,
        "fp8_supported": fp8_supported,
        "mps_available": mps_available,
        "multi_gpu_ready": len(live_gpus) > 1,
    }


def get_live_system_stats() -> dict[str, Any]:
    """Real-time GPU VRAM/Util/Temp/Power + System RAM + CPU snapshot."""
    return {
        "gpus": _query_nvidia_smi_live(),
        "ram": _read_ram_stats(),
        "cpu": _read_cpu_stats(),
    }
