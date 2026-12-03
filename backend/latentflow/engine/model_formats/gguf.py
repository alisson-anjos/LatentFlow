"""GGUF (llama.cpp and ComfyUI-GGUF): typed key/value metadata followed by tensor descriptions."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any, BinaryIO

from latentflow.engine.model_formats.common import tensor

_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
#: tensor type -> (name, bytes per block, values per block)
_TYPES = {0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32), 6: ("Q5_0", 22, 32), 7: ("Q5_1", 24, 32),
          8: ("Q8_0", 34, 32), 10: ("Q2_K", 84, 256), 11: ("Q3_K", 110, 256), 12: ("Q4_K", 144, 256), 13: ("Q5_K", 176, 256),
          14: ("Q6_K", 210, 256), 15: ("Q8_K", 292, 256), 24: ("I8", 1, 1), 25: ("I16", 2, 1), 26: ("I32", 4, 1),
          27: ("I64", 8, 1), 28: ("F64", 8, 1), 30: ("BF16", 2, 1)}
_LONG_LIST = 64


def _value(handle: BinaryIO, kind: int) -> Any:
    if kind in _SCALARS:
        layout = _SCALARS[kind]
        return struct.unpack(layout, handle.read(struct.calcsize(layout)))[0]
    if kind == 8:
        return _text(handle)
    if kind == 9:
        inner, count = struct.unpack("<IQ", handle.read(12))
        if count > 10_000_000:
            raise ValueError("Implausible list length in GGUF metadata.")
        items = [_value(handle, inner) for _ in range(count)]
        return items if count <= _LONG_LIST else {"entries": count, "first": items[:8]}
    raise ValueError(f"Unknown GGUF value type {kind}.")


def _text(handle: BinaryIO) -> str:
    length = struct.unpack("<Q", handle.read(8))[0]
    if length > 50_000_000:
        raise ValueError("Implausible text length in GGUF file.")
    return handle.read(length).decode("utf-8", errors="replace")


def read(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        if handle.read(4) != b"GGUF":
            raise ValueError("Not a GGUF file.")
        version = struct.unpack("<I", handle.read(4))[0]
        if version < 2:
            raise ValueError(f"GGUF version {version} is not supported.")
        tensor_count, pair_count = struct.unpack("<QQ", handle.read(16))
        metadata: dict[str, Any] = {"gguf.version": version}
        for _ in range(pair_count):
            key = _text(handle)
            metadata[key] = _value(handle, struct.unpack("<I", handle.read(4))[0])
        tensors = []
        for _ in range(tensor_count):
            name = _text(handle)
            rank = struct.unpack("<I", handle.read(4))[0]
            shape = list(struct.unpack(f"<{rank}Q", handle.read(8 * rank)))[::-1]  # stored fastest axis first
            kind = struct.unpack("<I", handle.read(4))[0]
            handle.read(8)  # data offset
            label, size, block = _TYPES.get(kind, (f"type {kind}", 0, 1))
            tensors.append(tensor(name, label, shape, math.prod(shape) // block * size))
    return {"format": "GGUF", "tensors": tensors, "metadata": metadata}
