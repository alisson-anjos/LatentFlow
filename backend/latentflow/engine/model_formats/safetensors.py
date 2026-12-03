from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

from latentflow.engine.model_formats.common import tensor

MAX_HEADER = 100 * 1024 * 1024
_SIZES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
          "F8_E4M3": 1, "F8_E5M2": 1, "U16": 2, "U32": 4, "U64": 8}


def read(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) < 8:
            raise ValueError("Not a safetensors file: too short.")
        length = struct.unpack("<Q", prefix)[0]
        if length > MAX_HEADER or length > path.stat().st_size:
            raise ValueError("Not a safetensors file: implausible header length.")
        try:
            header = json.loads(handle.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Not a safetensors file: the header is not JSON.") from exc
    metadata = header.pop("__metadata__", None) or {}
    tensors = []
    for name, entry in header.items():
        shape, dtype = list(entry.get("shape", [])), str(entry.get("dtype", "?"))
        tensors.append(tensor(name, dtype, shape, math.prod(shape) * _SIZES.get(dtype, 0)))
    return {"format": "safetensors", "tensors": tensors, "metadata": metadata}
