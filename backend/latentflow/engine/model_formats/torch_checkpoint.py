"""PyTorch checkpoints (zip format). The pickle inside is read with an unpickler that never imports or calls
anything from the file: every global becomes an inert placeholder, so a hostile file cannot run code."""

from __future__ import annotations

import io
import math
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

from latentflow.engine.model_formats.common import tensor

MAX_PICKLE = 200 * 1024 * 1024
_STORAGES = {"FloatStorage": ("F32", 4), "HalfStorage": ("F16", 2), "BFloat16Storage": ("BF16", 2), "DoubleStorage": ("F64", 8),
             "LongStorage": ("I64", 8), "IntStorage": ("I32", 4), "ShortStorage": ("I16", 2), "CharStorage": ("I8", 1),
             "ByteStorage": ("U8", 1), "BoolStorage": ("BOOL", 1)}


class _Global:
    """Stands for something the file names; calling or filling it only records what was passed."""

    def __init__(self, module: str, name: str) -> None:
        self.module, self.name = module, name

    def __call__(self, *args: Any, **kwargs: Any) -> "Any":
        if self.name.startswith("_rebuild_tensor") or self.name == "_rebuild_qtensor":
            storage, _, shape = args[0], args[1], args[2]
            return _Tensor(storage, list(shape))
        if self.name == "_rebuild_parameter":
            return args[0]
        if self.name == "OrderedDict":
            return OrderedDict()
        return _Object(f"{self.module}.{self.name}")


class _Object:
    def __init__(self, kind: str) -> None:
        self.kind = kind

    def __setstate__(self, state: Any) -> None:
        pass

    def append(self, item: Any) -> None:
        pass

    def extend(self, items: Any) -> None:
        pass

    def __setitem__(self, key: Any, value: Any) -> None:
        pass


class _Storage:
    def __init__(self, dtype: str, size: int) -> None:
        self.dtype, self.item_size = dtype, size


class _Tensor:
    def __init__(self, storage: Any, shape: list[int]) -> None:
        self.storage, self.shape = storage, shape

    def __setstate__(self, state: Any) -> None:
        pass


class _InertUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        return _Global(module, name)

    def persistent_load(self, identifier: Any) -> Any:
        kind = identifier[1] if isinstance(identifier, tuple) and len(identifier) > 1 else None
        dtype, size = _STORAGES.get(getattr(kind, "name", ""), (getattr(kind, "name", "?"), 0))
        return _Storage(dtype, size)


def _walk(value: Any, name: str, tensors: list, metadata: dict, depth: int = 0) -> None:
    if isinstance(value, _Tensor):
        storage = value.storage if isinstance(value.storage, _Storage) else _Storage("?", 0)
        tensors.append(tensor(name or "tensor", storage.dtype, value.shape, math.prod(value.shape) * storage.item_size))
    elif isinstance(value, dict) and depth < 12:
        for key, item in value.items():
            _walk(item, f"{name}.{key}" if name else str(key), tensors, metadata, depth + 1)
    elif isinstance(value, (list, tuple)) and depth < 12 and any(isinstance(v, (_Tensor, dict)) for v in value):
        for index, item in enumerate(value):
            _walk(item, f"{name}.{index}" if name else str(index), tensors, metadata, depth + 1)
    elif isinstance(value, (str, int, float, bool, type(None))):
        if len(metadata) < 500:
            metadata[name or "value"] = value
    elif isinstance(value, (list, tuple)):
        metadata[name or "value"] = [v for v in value[:32] if isinstance(v, (str, int, float, bool))]
    elif isinstance(value, _Object) and len(metadata) < 500:
        metadata[name or "value"] = f"object of type {value.kind} (not loaded)"


def read(path: Path) -> dict[str, Any]:
    if not zipfile.is_zipfile(path):
        raise ValueError("Only the zip based PyTorch format can be inspected (this is an old style pickle or another format).")
    with zipfile.ZipFile(path) as archive:
        entry = next((i for i in archive.infolist() if i.filename.endswith("data.pkl")), None)
        if entry is None:
            raise ValueError("No data.pkl inside: not a PyTorch checkpoint.")
        if entry.file_size > MAX_PICKLE:
            raise ValueError("The object description inside is too large to inspect.")
        payload = archive.read(entry)
    content = _InertUnpickler(io.BytesIO(payload)).load()
    tensors: list = []
    metadata: dict = {}
    _walk(content, "", tensors, metadata)
    return {"format": "PyTorch", "tensors": tensors, "metadata": metadata}
