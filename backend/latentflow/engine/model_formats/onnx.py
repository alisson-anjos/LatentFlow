"""ONNX: a small reader of the protocol buffer, enough for the graph's inputs, outputs, operators and weights.
Weight data is skipped over, never read."""

from __future__ import annotations

import math
import mmap
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from latentflow.engine.model_formats.common import tensor

_TYPES = {1: ("F32", 4), 2: ("U8", 1), 3: ("I8", 1), 4: ("U16", 2), 5: ("I16", 2), 6: ("I32", 4), 7: ("I64", 8), 8: ("STRING", 0),
          9: ("BOOL", 1), 10: ("F16", 2), 11: ("F64", 8), 12: ("U32", 4), 13: ("U64", 8), 16: ("BF16", 2), 17: ("F8_E4M3", 1)}
Span = tuple[int, int]


def _number(data: Any, position: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[position]
        position += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, position
        shift += 7
        if shift > 63:
            raise ValueError("Damaged ONNX file.")


def _fields(data: Any, span: Span) -> Iterator[tuple[int, int, Any]]:
    """(field number, wire type, value or span) of one message."""
    position, end = span
    while position < end:
        key, position = _number(data, position)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, position = _number(data, position)
        elif wire == 2:
            length, position = _number(data, position)
            value = (position, position + length)
            position += length
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            value, position = (position, position + size), position + size
        else:
            raise ValueError("Damaged ONNX file: unknown field type.")
        if position > end:
            raise ValueError("Damaged ONNX file: a field runs past its message.")
        yield field, wire, value


def _text(data: Any, span: Span) -> str:
    return bytes(data[span[0] : span[1]]).decode("utf-8", errors="replace")


def _tensor(data: Any, span: Span) -> dict[str, Any]:
    shape: list[int] = []
    kind, name = 0, ""
    for field, wire, value in _fields(data, span):
        if field == 1 and wire == 0:
            shape.append(value)
        elif field == 1 and wire == 2:  # packed
            position = value[0]
            while position < value[1]:
                number, position = _number(data, position)
                shape.append(number)
        elif field == 2:
            kind = value
        elif field == 8:
            name = _text(data, value)
    label, size = _TYPES.get(kind, (f"type {kind}", 0))
    return tensor(name or "unnamed", label, shape, math.prod(shape) * size)


def _value_info(data: Any, span: Span) -> str:
    name, kind, shape = "", "", []
    for field, _, value in _fields(data, span):
        if field == 1:
            name = _text(data, value)
        elif field == 2:
            for sub, _, inner in _fields(data, value):
                if sub != 1:
                    continue
                for part, _, item in _fields(data, inner):
                    if part == 1:
                        kind = _TYPES.get(item, (str(item), 0))[0]
                    elif part == 2:
                        for _, _, dim in _fields(data, item):
                            entry: Any = "?"
                            for which, _, v in _fields(data, dim):
                                entry = v if which == 1 else _text(data, v)
                            shape.append(entry)
    return f"{name}: {kind} [{' × '.join(str(d) for d in shape)}]"


def read(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        metadata: dict[str, Any] = {}
        tensors: list = []
        graph = None
        opsets = []
        for field, wire, value in _fields(data, (0, len(data))):
            if field == 1 and wire == 0:
                metadata["ir_version"] = value
            elif field in (2, 3) and wire == 2:
                metadata["producer_name" if field == 2 else "producer_version"] = _text(data, value)
            elif field == 7 and wire == 2:
                graph = value
            elif field == 8 and wire == 2:
                domain, version = "", 0
                for sub, _, inner in _fields(data, value):
                    if sub == 1:
                        domain = _text(data, inner)
                    elif sub == 2:
                        version = inner
                opsets.append(f"{domain or 'ai.onnx'} {version}")
            elif field == 14 and wire == 2:
                pair = {sub: _text(data, inner) for sub, _, inner in _fields(data, value)}
                metadata[pair.get(1, "key")] = pair.get(2, "")
        if graph is None:
            raise ValueError("Not an ONNX model: no graph inside.")
        operators: Counter = Counter()
        inputs, outputs, names = [], [], set()
        for field, _, value in _fields(data, graph):
            if field == 1:
                operators.update(_text(data, inner) for sub, _, inner in _fields(data, value) if sub == 4)
            elif field == 5:
                entry = _tensor(data, value)
                names.add(entry["name"])
                tensors.append(entry)
            elif field == 11:
                inputs.append(_value_info(data, value))
            elif field == 12:
                outputs.append(_value_info(data, value))
    metadata.update({"opsets": opsets, "inputs": [i for i in inputs if i.split(":")[0] not in names], "outputs": outputs,
                     "operators": dict(operators.most_common())})
    return {"format": "ONNX", "tensors": tensors, "metadata": metadata, "kind": f"graph of {sum(operators.values())} operators"}
