#!/usr/bin/env python3
"""Universal GPU runtime probe and CUDA self-heal helper for LatentFlow.

Zero external dependencies beyond Python stdlib (and ``torch`` if installed).
Runs in <0.5s when CUDA already works. When ``nvidia-smi`` sees an NVIDIA GPU
but ``torch.cuda`` fails a real kernel smoke test (e.g. host driver older than
the baked PyTorch CUDA wheel, or unsupported SM architecture), installs the
highest compatible PyTorch wheel for that driver into ``sys.executable``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_nvidia_smi() -> dict[str, Any]:
    """Return GPU count, driver version, and max supported CUDA (major, minor)."""
    info: dict[str, Any] = {
        "has_nvidia_smi": False,
        "gpu_count": 0,
        "driver_version": None,
        "driver_cuda": None,
        "gpu_names": [],
    }
    try:
        raw = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
    except Exception:
        return info
    if raw.returncode != 0:
        return info
    text = raw.stdout or ""
    info["has_nvidia_smi"] = True
    m_drv = re.search(r"Driver Version:\s*([\d.]+)", text)
    if m_drv:
        info["driver_version"] = m_drv.group(1)
    m_cuda = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", text)
    if m_cuda:
        info["driver_cuda"] = (int(m_cuda.group(1)), int(m_cuda.group(2)))
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if q.returncode == 0:
            names = [line.strip() for line in q.stdout.splitlines() if line.strip()]
            info["gpu_names"] = names
            info["gpu_count"] = len(names)
    except Exception:
        pass
    return info


def choose_pytorch_wheel(driver_cuda: tuple[int, int] | None) -> tuple[str, list[str]]:
    """Pick the highest compatible PyTorch CUDA wheel index and package pins."""
    maj, mn = driver_cuda or (12, 4)
    if (maj, mn) >= (12, 8):
        return ("https://download.pytorch.org/whl/cu128", ["torch", "torchvision"])
    if (maj, mn) >= (12, 6):
        return ("https://download.pytorch.org/whl/cu126", ["torch", "torchvision"])
    if (maj, mn) >= (12, 4):
        return ("https://download.pytorch.org/whl/cu124", ["torch==2.6.0", "torchvision==0.21.0"])
    if (maj, mn) >= (12, 1):
        return ("https://download.pytorch.org/whl/cu121", ["torch==2.5.1", "torchvision==0.20.1"])
    return ("https://download.pytorch.org/whl/cu118", ["torch==2.5.1", "torchvision==0.20.1"])


def probe_torch_cuda(python_exe: str | None = None) -> dict[str, Any]:
    """Run an isolated subprocess smoke test verifying a real CUDA kernel launch."""
    exe = python_exe or sys.executable
    snippet = (
        "import json, torch\n"
        "out = {'torch_version': torch.__version__, 'torch_cuda': torch.version.cuda, "
        "'cuda_available': False, 'device_name': None, 'capability': None, "
        "'bf16_supported': False, 'mps_available': bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available()), "
        "'error': None}\n"
        "try:\n"
        "    if torch.cuda.is_available():\n"
        "        torch.cuda.init()\n"
        "        v = torch.zeros(1, device='cuda').sum().item()\n"
        "        if v != 0.0:\n"
        "            raise RuntimeError(f'Unexpected CUDA smoke test result: {v}')\n"
        "        out['cuda_available'] = True\n"
        "        out['device_name'] = torch.cuda.get_device_name(0)\n"
        "        out['capability'] = list(torch.cuda.get_device_capability(0))\n"
        "        out['bf16_supported'] = bool(torch.cuda.is_bf16_supported())\n"
        "    else:\n"
        "        try:\n"
        "            torch.cuda.init()\n"
        "        except Exception as exc:\n"
        "            out['error'] = repr(exc)\n"
        "except Exception as exc:\n"
        "    out['error'] = repr(exc)\n"
        "print(json.dumps(out))\n"
    )
    try:
        proc = subprocess.run([exe, "-c", snippet], capture_output=True, text=True, timeout=45)
    except Exception as exc:
        return {"cuda_available": False, "error": repr(exc), "torch_version": None, "torch_cuda": None}
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                pass
    return {
        "cuda_available": False,
        "error": (proc.stderr or proc.stdout or f"exit {proc.returncode}")[-500:],
        "torch_version": None,
        "torch_cuda": None,
    }


_HOST_CUDA_ERROR_MARKERS = (
    "error 802",
    "system not yet initialized",
    "error 804",
    "nvidia-fabricmanager",
    "forward compatibility was attempted on non supported hw",
)


def is_host_cuda_error(error: str | None) -> bool:
    """Return True when CUDA failed due to an unrecoverable host driver/fabric fault."""
    msg = (error or "").lower()
    return any(marker in msg for marker in _HOST_CUDA_ERROR_MARKERS)


def _find_uv() -> str | None:
    for candidate in (shutil.which("uv"), "/root/.local/bin/uv", "/usr/local/bin/uv"):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def _write_diag(path: Path, report: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


def ensure_gpu_runtime() -> dict[str, Any]:
    """Probe hardware and reinstall matching PyTorch CUDA wheel only if mismatched."""
    diag_path = Path(os.environ.get("LATENTFLOW_HW_DIAG", "/app/workspace/hardware_runtime.json"))
    wheel_cache = os.environ.get("LATENTFLOW_WHEEL_CACHE", "/app/workspace/cache/uv")
    skip_autofix = os.environ.get("LATENTFLOW_SKIP_CUDA_AUTOFIX", "").lower() in ("1", "true", "yes")

    smi = parse_nvidia_smi()
    before = probe_torch_cuda(sys.executable)
    report: dict[str, Any] = {
        "nvidia_smi": smi,
        "before": before,
        "action": "none",
        "install_log_tail": None,
        "after": before,
    }

    if smi["gpu_count"] > 0 and not before.get("cuda_available"):
        if skip_autofix:
            report["action"] = "skipped_by_env"
        elif is_host_cuda_error(before.get("error")):
            report["action"] = "host_error_unrecoverable"
            report["hint"] = (
                "Host NVIDIA Fabric Manager or GPU driver initialization failed "
                "(e.g. CUDA Error 802 on SXM/NVSwitch). Redeploy on another GPU host."
            )
            print(
                f"[ensure_gpu_runtime] UNRECOVERABLE HOST CUDA ERROR: {before.get('error')}\n"
                f"[ensure_gpu_runtime] Skipping PyTorch reinstall — {report['hint']}",
                flush=True,
            )
        else:
            index_url, pkgs = choose_pytorch_wheel(smi.get("driver_cuda"))
            report["action"] = f"reinstall:{index_url}:{','.join(pkgs)}"
            print(
                f"[ensure_gpu_runtime] Detected {smi['gpu_count']} NVIDIA GPU(s) "
                f"(driver CUDA {smi.get('driver_cuda')}), but PyTorch CUDA failed "
                f"({before.get('error')}). Reinstalling {pkgs} from {index_url}...",
                flush=True,
            )
            uv = _find_uv()
            if uv:
                cmd = [
                    uv,
                    "pip",
                    "install",
                    "--cache-dir",
                    wheel_cache,
                    "--python",
                    sys.executable,
                    "--index-url",
                    index_url,
                    "--extra-index-url",
                    "https://pypi.org/simple",
                    "--reinstall",
                    *pkgs,
                ]
            else:
                cmd = [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--cache-dir",
                    wheel_cache,
                    "--index-url",
                    index_url,
                    "--extra-index-url",
                    "https://pypi.org/simple",
                    "--force-reinstall",
                    "--no-deps",
                    *pkgs,
                ]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                report["install_rc"] = res.returncode
                report["install_log_tail"] = ((res.stdout or "") + "\n" + (res.stderr or ""))[-1500:]
            except Exception as exc:
                report["install_rc"] = -1
                report["install_log_tail"] = repr(exc)
            report["after"] = probe_torch_cuda(sys.executable)
            print(
                f"[ensure_gpu_runtime] Post-install CUDA available={report['after'].get('cuda_available')} "
                f"torch={report['after'].get('torch_version')} cuda={report['after'].get('torch_cuda')}",
                flush=True,
            )
    else:
        print(
            f"[ensure_gpu_runtime] Hardware OK: gpus={smi['gpu_count']} "
            f"cuda_available={before.get('cuda_available')} torch={before.get('torch_version')} "
            f"mps={before.get('mps_available')}",
            flush=True,
        )

    _write_diag(diag_path, report)
    return report


if __name__ == "__main__":
    ensure_gpu_runtime()
