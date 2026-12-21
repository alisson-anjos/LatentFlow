"""Latents and prompt embeddings kept on disk between runs, reused only while nothing that shaped them changed.

A key covers each file by its content (size and a fingerprint of its bytes, not its path or date), everything the
data nodes decided for it (bucket, crop, operations, augmentation draw, caption, guides) and the encoder side of the
graph. Anything else is a miss. Because no path enters the key, a cache folder can be copied to another machine
(or uploaded and downloaded on a pod) and reused there with the same dataset and model files.

Entries written with the older, path-based keys are found too and renamed to the new key the first time they are
read, so an existing cache keeps working."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable

import torch

from latentflow.engine.data_pipeline import Item, VIDEO_EXTS

#: raise when the way samples are encoded changes, so older entries are no longer used
VERSION = 2
#: the content-based (portable) keys
PORTABLE = "portable-1"
_SAMPLE = 64 * 1024


@functools.lru_cache(maxsize=65536)
def _fingerprint(resolved: str, size: int, mtime_ns: int) -> str:
    """Hash of the size and three 64 KiB samples (start, middle, end): different files never share it in practice,
    and it costs ~200 KiB of reading per file however large the file is. Cached per (path, size, date)."""
    digest = hashlib.blake2b(str(size).encode(), digest_size=16)
    with open(resolved, "rb") as f:
        for offset in sorted({0, max(0, size // 2 - _SAMPLE // 2), max(0, size - _SAMPLE)}):
            f.seek(offset)
            digest.update(f.read(_SAMPLE))
    return digest.hexdigest()


def file_fingerprint(path: Path | str) -> list[Any]:
    """A file by its content only: the same on every machine that has the same bytes."""
    path = Path(path)
    if not path.is_file():
        return ["missing", path.name]
    info = path.stat()
    return ["file", info.st_size, _fingerprint(str(path.resolve()), info.st_size, info.st_mtime_ns)]


def file_stamp(path: Path | str) -> list[Any]:
    """The older, machine-bound form (absolute path, size, date); only used to find entries written with it."""
    path = Path(path)
    if not path.is_file():
        return [str(path), None]
    info = path.stat()
    return [str(path.resolve()), info.st_size, info.st_mtime_ns]


@dataclasses.dataclass(frozen=True)
class ItemIdentity:
    """An item reduced to what changes its pixels or sound (see ``item_identity``)."""

    item: Item


def canonical(value: Any, portable: bool = True) -> Any:
    """A JSON form that is the same in every process (and, when ``portable``, on every machine)."""
    stamp = file_fingerprint if portable else file_stamp
    if isinstance(value, ItemIdentity):
        # the older keys canonicalized an item twice (once in item_identity, once in key)
        inner = canonical(value.item, portable)
        return inner if portable else canonical(inner, False)
    if isinstance(value, Path):
        return stamp(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [
            type(value).__name__,
            {
                f.name: canonical(getattr(value, f.name), portable)
                for f in dataclasses.fields(value)
                if not (isinstance(value, Item) and (f.name == "stream_tag" or (f.name in {"muted", "audio_path"} and value.path.suffix.lower() not in VIDEO_EXTS)))
            },
        ]
    if isinstance(value, dict):
        return {str(k): canonical(v, portable) for k, v in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [canonical(v, portable) for v in value]
    if callable(value):
        return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', type(value).__name__)}"
    if isinstance(value, str) and 2 < len(value) < 400 and os.path.sep in value and os.path.isfile(value):
        return stamp(value)  # a file named by a setting (an overlay, a mask, a model) counts with its content
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return f"<{type(value).__name__}>"


def item_identity(item: Item) -> ItemIdentity:
    """The parts of an item that change its pixels or sound; the score of a curator and the loss mask do not."""
    return ItemIdentity(dataclasses.replace(item, score=None, caption="", mask=None))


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
    def __init__(self, folder: Path, setup: Any, reuse: bool = True, storage: str = "", legacy_setup: Any = None) -> None:
        """``legacy_setup``: the setup as the older, path-based keys described it, to find entries written with them."""
        self.folder = folder
        self.setup = canonical(setup)
        self.legacy_setup = canonical(legacy_setup, portable=False) if legacy_setup is not None else None
        self.reuse = reuse
        self.storage = {"fp16": torch.float16, "fp8": torch.float8_e4m3fn}.get(storage)
        self.hits = 0
        self.misses = 0
        self.migrated = 0
        self._legacy_keys: dict[str, str] = {}

    def key(self, *parts: Any) -> str:
        text = json.dumps([PORTABLE, VERSION, self.setup, canonical(list(parts))], sort_keys=True)
        key = hashlib.sha256(text.encode()).hexdigest()[:40]
        if self.legacy_setup is not None:
            old = json.dumps([VERSION, self.legacy_setup, canonical(list(parts), portable=False)], sort_keys=True)
            self._legacy_keys[key] = hashlib.sha256(old.encode()).hexdigest()[:40]
        return key

    def _adopt_legacy(self, key: str, file: Path) -> None:
        """An entry stored under the older key of ``key`` takes the new name (once)."""
        old = self._legacy_keys.get(key)
        if old is None or file.is_file():
            return
        previous = self.folder / f"{old}.pt"
        if previous.is_file():
            try:
                os.replace(previous, file)
                self.migrated += 1
            except OSError:
                pass

    def fetch(self, key: str, make: Callable[[], Any]) -> Any:
        """The stored value for ``key``, or ``make()``, which is then stored."""
        file = self.folder / f"{key}.pt"
        if self.reuse:
            self._adopt_legacy(key, file)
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
