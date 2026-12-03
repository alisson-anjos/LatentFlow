"""The shape of every report."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

#: listing more than this would only slow the browser down
MAX_TENSORS = 20_000


def tensor(name: str, dtype: str, shape: list, size: int) -> dict[str, Any]:
    parameters = math.prod(d for d in shape if isinstance(d, int)) if shape else 1
    return {"name": name, "dtype": dtype, "shape": shape, "parameters": parameters, "bytes": size}


def structured(value: Any) -> Any:
    """Text that holds JSON is shown as a structure."""
    if isinstance(value, str) and value[:1] in "{[":
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def adapter_of(tensors: list[dict[str, Any]]) -> dict[str, Any] | None:
    downs = [t for t in tensors if t["name"].endswith((".lora_down.weight", ".lora_A.weight"))]
    if not downs:
        return None
    return {"layers": len(downs), "ranks": sorted({t["shape"][0] for t in downs if t["shape"]}),
            "dora": any(t["name"].endswith(".dora_scale") for t in tensors),
            "alpha_stored": any(t["name"].endswith(".alpha") for t in tensors)}


def _order(name: str) -> list:
    return [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"[._/]", name)]


def report(path: Path, format: str, tensors: list[dict[str, Any]], metadata: dict[str, Any], kind: str = "") -> dict[str, Any]:
    dtypes: dict[str, dict[str, int]] = {}
    for entry in tensors:
        bucket = dtypes.setdefault(entry["dtype"], {"tensors": 0, "bytes": 0})
        bucket["tensors"] += 1
        bucket["bytes"] += entry["bytes"]
    adapter = adapter_of(tensors)
    if adapter:
        kind = "LoRA adapter"
    elif not kind:
        quantized = any(t["name"].endswith((".comfy_quant", ".weight_scale")) for t in tensors)
        kind = "quantized checkpoint" if quantized else "checkpoint"
    tensors = sorted(tensors, key=lambda t: _order(t["name"]))
    return {"name": path.name, "format": format, "file_bytes": path.stat().st_size, "kind": kind, "adapter": adapter,
            "tensor_count": len(tensors), "parameters": sum(t["parameters"] for t in tensors), "dtypes": dtypes,
            "metadata": {k: structured(v) for k, v in metadata.items()}, "tensors": tensors[:MAX_TENSORS],
            "truncated": len(tensors) > MAX_TENSORS}
