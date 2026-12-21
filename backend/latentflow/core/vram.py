"""The GPU memory the Studio's own process holds, freeing it between runs, and naming what still holds it.

Freeing never restarts anything: it drops what the Studio keeps between runs, collects garbage and gives PyTorch's
cached blocks back to the driver. Memory that is still allocated after that belongs to live objects; `holders` names
them (the model classes and what refers to them), so a leak can be reported and fixed instead of guessed.
"""

from __future__ import annotations

import gc
import sys
import types
from typing import Any, Callable, Iterable

MB = 1024 * 1024
#: allocated memory below this, once no run is active, is noise (kernels' workspaces, small caches)
LEFTOVER_MB = 256


def _torch():
    """torch only when this process already uses CUDA: asking a fresh process would create a context (~500 MB)."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return None
    return torch


def usage() -> list[dict[str, Any]]:
    """Per GPU: memory held by live tensors of this process, and memory PyTorch keeps reserved for it."""
    torch = _torch()
    if torch is None:
        return []
    return [{"index": index, "allocated_mb": round(torch.cuda.memory_allocated(index) / MB),
             "reserved_mb": round(torch.cuda.memory_reserved(index) / MB)}
            for index in range(torch.cuda.device_count())]


def _cuda_bytes(tensors: Iterable[Any], seen: set[int]) -> int:
    total = 0
    for tensor in tensors:
        if tensor is None or not getattr(tensor, "is_cuda", False):
            continue
        storage = tensor.untyped_storage()
        key = storage.data_ptr()
        if key in seen:
            continue
        seen.add(key)
        total += storage.nbytes()
    return total


def _referrer(obj: Any, skip: set[int]) -> str:
    """A short name for what keeps `obj` alive (frames, containers and the scan itself are looked through)."""
    for ref in gc.get_referrers(obj):
        if id(ref) in skip or isinstance(ref, (types.FrameType, list)):
            continue
        if isinstance(ref, dict):  # an attribute dict: name its owner
            for owner in gc.get_referrers(ref):
                if getattr(owner, "__dict__", None) is ref:
                    name = next((k for k, v in ref.items() if v is obj), "?")
                    return f"{type(owner).__module__}.{type(owner).__qualname__}.{name}"
            continue
        if isinstance(ref, types.CellType):
            return "a closure"
        attrs = getattr(ref, "__dict__", None)  # Python 3.13 objects refer to their attributes directly
        name = next((k for k, v in attrs.items() if v is obj), None) if isinstance(attrs, dict) else None
        return f"{type(ref).__module__}.{type(ref).__qualname__}" + (f".{name}" if name else "")
    return "unknown"


def holders(limit: int = 8) -> list[dict[str, Any]]:
    """The largest top-level models still on the GPU, with what refers to them, and the loose tensors."""
    torch = _torch()
    if torch is None:
        return []
    modules = [obj for obj in gc.get_objects() if isinstance(obj, torch.nn.Module)]
    children = {id(child) for module in modules for child in module.children()}
    seen: set[int] = set()
    found = []
    for module in modules:
        if id(module) in children:
            continue
        size = _cuda_bytes([*module.parameters(), *module.buffers()], seen)
        if size >= MB:
            found.append((size, module))
    found.sort(key=lambda pair: pair[0], reverse=True)
    skip = {id(modules), id(found)}
    out = [{"what": f"{type(module).__module__}.{type(module).__qualname__}", "mb": round(size / MB),
            "held_by": _referrer(module, skip)} for size, module in found[:limit]]
    loose = _cuda_bytes((obj for obj in gc.get_objects() if isinstance(obj, torch.Tensor)), seen)
    if loose >= MB:
        out.append({"what": "tensors outside a model", "mb": round(loose / MB), "held_by": ""})
    return out


def free(drop: Iterable[Callable[[], None]] = ()) -> dict[str, Any]:
    """Drop what the Studio keeps between runs (`drop`), collect garbage and return the cached blocks. Reports the
    memory before and after, and what still holds memory when some is left."""
    before = usage()
    for release in drop:
        release()
    gc.collect()
    torch = _torch()
    if torch is not None:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    after = usage()
    stuck = sum(gpu["allocated_mb"] for gpu in after) > LEFTOVER_MB
    return {"before": before, "after": after, "freed_mb": sum(g["reserved_mb"] for g in before) - sum(g["reserved_mb"] for g in after),
            "stuck": stuck, "holders": holders() if stuck else []}
