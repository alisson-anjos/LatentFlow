"""NumPy ``.npy`` and ``.npz``: only the array headers are read."""

from __future__ import annotations

import ast
import math
import struct
import zipfile
from pathlib import Path
from typing import Any, BinaryIO

from latentflow.engine.model_formats.common import tensor


def _header(handle: BinaryIO, name: str) -> dict[str, Any]:
    if handle.read(6) != b"\x93NUMPY":
        raise ValueError(f"{name} is not a NumPy array.")
    major = handle.read(2)[0]
    layout = "<H" if major == 1 else "<I"
    length = struct.unpack(layout, handle.read(struct.calcsize(layout)))[0]
    if length > 1_000_000:
        raise ValueError("Implausible NumPy header.")
    info = ast.literal_eval(handle.read(length).decode("latin1"))  # literals only
    dtype, shape = str(info["descr"]), list(info["shape"])
    digits = "".join(c for c in dtype[2:] if c.isdigit())
    return tensor(name, dtype, shape, math.prod(shape) * int(digits or 0))


def read(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".npy":
        with path.open("rb") as handle:
            tensors = [_header(handle, path.stem)]
    else:
        with zipfile.ZipFile(path) as archive:
            tensors = []
            for entry in archive.namelist():
                with archive.open(entry) as handle:
                    tensors.append(_header(handle, entry.removesuffix(".npy")))
    return {"format": "NumPy", "tensors": tensors, "metadata": {}, "kind": "arrays"}
