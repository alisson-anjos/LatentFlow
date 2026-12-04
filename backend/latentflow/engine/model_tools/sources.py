"""Where a model's weights come from: one ``.safetensors`` file, a folder of shards, or a Hugging Face repository."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

#: files copied next to converted shards so the folder still loads as the same model (code is never copied)
SIDE_FILES = ("*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken", "tokenizer*", "*/tokenizer*", "*/*.json",
              "*/*.txt", "*/*.jinja")
_REPO_ID = re.compile(r"^[\w.-]+/[\w.-]+$")
INDEX = "model.safetensors.index.json"


@dataclass(frozen=True)
class ModelSource:
    shards: tuple[Path, ...]
    folder: Path | None  # the model folder, for the files beside the weights; None for a lone file
    label: str

    @property
    def sharded(self) -> bool:
        return self.folder is not None

    @property
    def size(self) -> int:
        return sum(shard.stat().st_size for shard in self.shards)


def _shards_of(folder: Path) -> tuple[Path, ...]:
    index = folder / INDEX
    if index.is_file():
        names = dict.fromkeys(json.loads(index.read_text())["weight_map"].values())  # file order, no repeats
        return tuple(folder / name for name in names)
    found = tuple(sorted(folder.glob("*.safetensors")))
    if not found:
        raise RuntimeError(f"{folder} holds no .safetensors files.")
    return found


def model_source(raw: str, resolve) -> ModelSource:
    """``raw``: a .safetensors file, a folder of shards, or a Hugging Face repository id (``org/name``)."""
    text = raw.strip()
    if not text:
        raise RuntimeError("Model File: give a .safetensors file, a folder of shards or a Hugging Face repository id.")
    path = resolve(text)
    if path.is_file():
        if path.suffix.lower() not in (".safetensors", ".sft"):
            raise RuntimeError(f"Model File: {path.name} is not a .safetensors file.")
        return ModelSource((path,), None, path.name)
    if path.is_dir():
        return ModelSource(_shards_of(path), path, path.name)
    if _REPO_ID.match(text):
        from huggingface_hub import snapshot_download

        # weights plus configuration and tokenizer files; never the repository's Python code
        folder = Path(snapshot_download(text, allow_patterns=["*.safetensors", *SIDE_FILES]))
        return ModelSource(_shards_of(folder), folder, text)
    raise RuntimeError(f"Model File: '{text}' is not a file, a folder or a Hugging Face repository id.")
