"""Python packages that only some models need, installed from the interface when a workflow asks for them."""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Extra:
    title: str
    purpose: str
    modules: tuple[str, ...]
    needs_gb: float


#: Only these can be installed: the interface never sends package names.
EXTRAS = {
    "entropack": Extra("EntroPack", "Reads the EntroPack versions of MAGI-2. Needs an NVIDIA GPU.",
                       ("entropack", "cupy", "dahuffman"), 1.0),
}


@dataclass
class _Job:
    state: str = "idle"  # idle, running, failed
    log: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)


_jobs = {name: _Job() for name in EXTRAS}


def missing(name: str) -> bool:
    return any(importlib.util.find_spec(module) is None for module in EXTRAS[name].modules)


def _requirements(name: str) -> list[list[str]]:
    """The arguments of each install command. EntroPack goes in without its dependencies, which would replace PyTorch."""
    import torch

    new_cuda = str(torch.version.cuda or "").startswith("13")
    return {"entropack": [["numpy>=1.23", "dahuffman>=0.4", "cupy-cuda13x>=14" if new_cuda else "cupy-cuda12x<14"],
                          ["--no-deps", "entropack"]]}[name]


def _installer() -> list[str]:
    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip", "install"]
    if uv := shutil.which("uv"):
        return [uv, "pip", "install", "--python", sys.executable]
    raise RuntimeError("Neither pip nor uv was found to install packages.")


def commands(name: str) -> list[list[str]]:
    installer = _installer()
    return [installer + arguments for arguments in _requirements(name)]


def _run(name: str) -> None:
    job = _jobs[name]
    try:
        for command in commands(name):
            done = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
            job.log = (done.stdout + done.stderr)[-2000:]
            if done.returncode:
                job.state = "failed"
                return
        importlib.invalidate_caches()
        if missing(name):
            job.state, job.log = "failed", "The packages were installed, but Python cannot find them. Restart LatentFlow."
        else:
            job.state = "idle"
    except Exception as exc:  # shown to the user instead of a lost thread
        job.state, job.log = "failed", str(exc)


def install(name: str) -> None:
    job, extra = _jobs[name], EXTRAS[name]
    with job.lock:
        if job.state == "running" or not missing(name):
            return
        free = shutil.disk_usage(sys.prefix).free / 1e9
        if free < extra.needs_gb:
            job.state, job.log = "failed", f"{extra.title} needs {extra.needs_gb:g} GB free on this disk; it has {free:.1f} GB."
            return
        job.state, job.log = "running", ""
    threading.Thread(target=_run, args=(name,), daemon=True, name=f"install-{name}").start()


def overview() -> list[dict[str, Any]]:
    return [{"id": name, "title": extra.title, "purpose": extra.purpose, "installed": not missing(name),
             "state": _jobs[name].state, "log": _jobs[name].log} for name, extra in EXTRAS.items()]
