"""Bounded working memory for deterministic model nodes in standalone graph passes."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from uuid import uuid4

from latentflow.engine.data_pipeline import Item

if TYPE_CHECKING:
    from latentflow.execution.core import NodeResult


def file_version(path: Path) -> tuple[int, ...] | None:
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def item_key(item: Item) -> tuple[Any, ...]:
    return (
        json.dumps(asdict(item), sort_keys=True, default=str),
        file_version(item.path),
        tuple(file_version(path) for path in item.guides),
    )


def settings_key(params: dict[str, Any], resolve_path: Callable[[str], Path]) -> str:
    local_files = {}
    for key, value in params.items():
        if isinstance(value, str) and value and any(part in key for part in ("path", "model_id", "repo", "checkpoint")):
            path = resolve_path(value)
            if path.is_dir():
                local_files[key] = sorted(
                    (str(file.relative_to(path)), file_version(file))
                    for file in path.rglob("*") if file.is_file()
                )
            else:
                local_files[key] = file_version(path)
    raw = json.dumps((params, local_files), sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass
class Entry:
    key: str
    result: NodeResult
    version: str
    size: int
    files: dict[Path, tuple[int, ...] | None]


class GraphReuse:
    """Retain the latest result per node and evict least recently used results first."""

    def __init__(self, max_bytes: int = 384 * 1024**2, max_entries: int = 64) -> None:
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._size = 0
        self._entries: OrderedDict[tuple[str, str], Entry] = OrderedDict()

    def get(self, slot: tuple[str, str], key: str) -> Entry | None:
        entry = self._entries.get(slot)
        if entry is None or entry.key != key:
            return None
        if any(version is None or file_version(path) != version for path, version in entry.files.items()):
            self._discard(slot)
            return None
        self._entries.move_to_end(slot)
        return entry

    def clear(self) -> None:
        """Forget every kept result (Free VRAM drops them with everything else kept between runs)."""
        self._entries.clear()
        self._size = 0

    def _discard(self, slot: tuple[str, str]) -> None:
        entry = self._entries.pop(slot, None)
        if entry is not None:
            self._size -= entry.size

    def put(self, slot: tuple[str, str], key: str, result: NodeResult) -> str | None:
        from torch import Tensor

        self._discard(slot)
        size = len(json.dumps(result.snapshot(), default=str))
        files = {}
        for items in result.values.values():
            for sample in items:
                size += sys.getsizeof(sample)
                if hasattr(sample, "tensors"):
                    for value in sample.tensors.values():
                        if isinstance(value, Tensor):
                            if value.device.type != "cpu" or value.requires_grad:
                                return None
                            size += value.untyped_storage().nbytes()
                        else:
                            size += len(json.dumps(value, default=str))
                    item = sample.item
                else:
                    item = sample
                    files[item.path] = file_version(item.path)
                size += len(json.dumps(asdict(item), default=str))

        if size > self.max_bytes:
            return None
        while self._entries and (self._size + size > self.max_bytes or len(self._entries) >= self.max_entries):
            self._discard(next(iter(self._entries)))
        version = uuid4().hex
        self._entries[slot] = Entry(key, result, version, size, files)
        self._size += size
        return version
