"""Latents and prompt embeddings kept on disk between runs, reused only while nothing that shaped them changed.

A key covers the file (path, size, modification time), everything the data nodes decided for it (bucket, crop,
operations, augmentation draw, caption, guides) and the encoder side of the graph. Anything else is a miss."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable

import torch

from latentflow.engine.data_pipeline import Item

#: raise when the way samples are encoded changes, so older entries are no longer used
VERSION = 2


def file_stamp(path: Path | str) -> list[Any]:
    path = Path(path)
    if not path.is_file():
        return [str(path), None]
    info = path.stat()
    return [str(path.resolve()), info.st_size, info.st_mtime_ns]


def canonical(value: Any) -> Any:
    """A JSON form that is the same in every process."""
    if isinstance(value, Path):
        return file_stamp(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [type(value).__name__, {f.name: canonical(getattr(value, f.name)) for f in dataclasses.fields(value)}]
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    if callable(value):
        return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', type(value).__name__)}"
    if isinstance(value, str) and 2 < len(value) < 400 and os.path.sep in value and os.path.isfile(value):
        return file_stamp(value)  # a file named by a setting (an overlay, a mask) counts with its content's date
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return f"<{type(value).__name__}>"


def item_identity(item: Item) -> Any:
    """The parts of an item that change its pixels or sound; the score of a curator and the loss mask do not."""
    return canonical(dataclasses.replace(item, score=None, caption="", mask=None))


def _convert(value: Any, change: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        return change(value)
    if isinstance(value, dict):
        return {k: _convert(v, change) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_convert(v, change) for v in value)
    return value


def _safe_types() -> list[type]:
    from latentflow.models.minimax_h3.video_sequence import Guide, Reference

    return [Guide, Reference]


class EncodeCache:
    def __init__(self, folder: Path, setup: Any, reuse: bool = True, storage: str = "") -> None:
        self.folder = folder
        self.setup = canonical(setup)
        self.reuse = reuse
        self.storage = {"fp16": torch.float16, "fp8": torch.float8_e4m3fn}.get(storage)
        self.hits = 0
        self.misses = 0

    def key(self, *parts: Any) -> str:
        text = json.dumps([VERSION, self.setup, canonical(list(parts))], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:40]

    def fetch(self, key: str, make: Callable[[], Any]) -> Any:
        """The stored value for ``key``, or ``make()``, which is then stored."""
        file = self.folder / f"{key}.pt"
        if self.reuse and file.is_file():
            try:
                with torch.serialization.safe_globals(_safe_types()):
                    stored = torch.load(file, map_location="cpu", weights_only=True)
                restored = self._restore(stored["value"], stored["dtypes"])
                self.hits += 1
                return restored
            except Exception:  # recompute and atomically replace an unreadable entry
                pass
        self.misses += 1
        value = make()
        dtypes: list[str] = []
        packed = _convert(value, lambda t: self._pack(t, dtypes))
        self.folder.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.folder, prefix=f".{key}.", suffix=".tmp", delete=False) as pending:
            partial = Path(pending.name)
        try:
            torch.save({"value": packed, "dtypes": dtypes}, partial)
            partial.replace(file)
        finally:
            partial.unlink(missing_ok=True)
        # with a smaller storage type the first run trains on exactly what later runs will read
        return self._restore(packed, dtypes)

    def _pack(self, tensor: torch.Tensor, dtypes: list[str]) -> torch.Tensor:
        dtypes.append(str(tensor.dtype).removeprefix("torch."))
        tensor = tensor.detach().cpu()
        if self.storage is not None and tensor.is_floating_point():
            tensor = tensor.to(self.storage)
        return tensor.contiguous().clone()

    @staticmethod
    def _restore(value: Any, dtypes: list[str]) -> Any:
        order = iter(dtypes)
        return _convert(value, lambda t: t.to(getattr(torch, next(order))))
