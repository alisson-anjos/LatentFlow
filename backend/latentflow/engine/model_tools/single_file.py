"""Joining the shards of a converted model into one ``.safetensors`` file, the form ComfyUI loads.

The tensors are never loaded: a ``.safetensors`` file is an 8 byte header length, a JSON header naming each tensor's
dtype, shape and byte range, then the bytes. The joined header is built from the shards' headers, then each shard's
bytes are copied after it in order, so memory stays flat whatever the model's size. With ``remove`` each shard is
deleted once copied, so the disk holds little more than the final file at any time."""

from __future__ import annotations

import json
import re
import shutil
import struct
from pathlib import Path

_CHUNK = 64 << 20


def _header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        return json.loads(handle.read(length)), 8 + length


def join_shards(shards: list[Path], target: Path, remove: bool = False, metadata: dict | None = None) -> int:
    """Write ``target`` holding every tensor of ``shards`` (in order); returns its size in bytes. ``metadata`` is
    added to the shards' header metadata (for example the base model a single file needs its configuration from)."""
    if not shards:
        raise RuntimeError("Single file: there are no shards to join.")
    headers, joined, found, offset = [], {}, {}, 0
    for shard in shards:
        header, start = _header(shard)
        found.update(header.pop("__metadata__", None) or {})
        # tensors of one shard keep their order and spacing; the shard's bytes go after the previous shard's
        entries = sorted(header.items(), key=lambda item: item[1]["data_offsets"][0])
        size = max((entry["data_offsets"][1] for _, entry in entries), default=0)
        for name, entry in entries:
            if name in joined:
                raise RuntimeError(f"Single file: tensor {name} is in more than one shard.")
            begin, end = entry["data_offsets"]
            joined[name] = {**entry, "data_offsets": [offset + begin, offset + end]}
        headers.append((shard, start, size))
        offset += size
    found.update(metadata or {})
    if found:
        joined["__metadata__"] = {key: str(value) for key, value in found.items()}
    text = json.dumps(joined, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)  # the data starts 8-byte aligned
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    with partial.open("wb") as out:
        out.write(struct.pack("<Q", len(text)))
        out.write(text)
        for shard, start, size in headers:
            with shard.open("rb") as handle:
                handle.seek(start)
                left = size
                while left:
                    chunk = handle.read(min(_CHUNK, left))
                    if not chunk:
                        raise RuntimeError(f"Single file: {shard.name} ended early.")
                    out.write(chunk)
                    left -= len(chunk)
            if remove:
                shard.unlink()
    partial.replace(target)
    return target.stat().st_size


_CACHE_NAME = re.compile(r"models--([^/]+?)--([^/]+)")


def base_model(source: str) -> str | None:
    """The Hugging Face repository a model came from: its id, or the one in a hub cache path
    (``.../models--Qwen--Qwen4-35B-A3B/snapshots/...``). A single file names it so a loader can fetch the
    configuration and tokenizer it no longer carries."""
    from latentflow.engine.model_tools.sources import _REPO_ID

    text = str(source).strip()
    if _REPO_ID.match(text) and not Path(text).exists():
        return text
    found = _CACHE_NAME.search(text.replace("\\", "/"))
    return f"{found.group(1)}/{found.group(2)}" if found else None


def join_folder(folder: Path, target: Path, metadata: dict | None = None) -> int:
    """Join a converted model folder's shards into ``target`` and remove the folder."""
    shards = sorted(Path(folder).glob("*.safetensors"))
    size = join_shards(shards, target, remove=True, metadata=metadata)
    shutil.rmtree(folder)
    return size
