"""Prompts for trainings without media: as text, or already encoded."""

from __future__ import annotations

import json
import mmap
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from latentflow.core.types import CompiledPlan
from latentflow.models.common.entropack import _SAFETENSORS_DTYPES

Resolve = Callable[[str], Path]


@dataclass
class Prompt:
    name: str
    text: str
    conditioning: dict[str, torch.Tensor] | None = None


def split_prompts(text: str, layout: str = "one_per_line") -> list[str]:
    parts = str(text or "").replace("\r\n", "\n")
    chunks = parts.split("\n\n") if layout == "blank_line_between" else parts.split("\n")
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def _read_file(path: Path, layout: str) -> list[str]:
    content = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() != ".jsonl":
        return split_prompts(content, layout)
    found = []
    for number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        text = row if isinstance(row, str) else next((row[k] for k in ("prompt", "text", "caption") if isinstance(row, dict) and row.get(k)), None)
        if not text:
            raise ValueError(f"Prompt Set: line {number} of {path.name} has no 'prompt', 'text' or 'caption'.")
        found.append(str(text).strip())
    return found


def read_prompts(params: dict[str, Any], resolve: Resolve) -> list[Prompt]:
    """The prompts of a Prompt Set node."""
    layout = str(params.get("layout") or "one_per_line")
    if str(params.get("source") or "text") == "text":
        texts = split_prompts(params.get("prompts") or "", layout)
    else:
        raw = str(params.get("path") or "").strip()
        path = resolve(raw) if raw else None
        if path is None or not path.exists():
            raise FileNotFoundError(f"Prompt Set: file or folder not found: '{raw}'")
        if path.is_dir():  # one prompt per file, as captions are stored
            files = sorted(path.glob("*.txt"))
            texts = [text for text in (f.read_text(encoding="utf-8-sig").strip() for f in files) if text]
        else:
            texts = _read_file(path, layout)
    limit = int(params.get("limit") or 0)
    texts = texts[:limit] if limit > 0 else texts
    if not texts:
        raise ValueError("Prompt Set: there are no prompts.")
    return [Prompt(f"prompt {i + 1}", text) for i, text in enumerate(texts)]


def _embedding(name: str, tensors: dict[str, torch.Tensor], metadata: dict[str, str]) -> Prompt:
    key = next((k for k in ("embeds", "text") if k in tensors), next(iter(tensors)) if len(tensors) == 1 else None)
    if key is None or tensors[key].ndim not in (2, 3):
        raise ValueError(f"Text Embeddings: '{name}' has no 'text' or 'embeds' tensor of the shape [tokens, features].")
    embeds = tensors[key]
    if embeds.ndim == 3:
        embeds = embeds[0]
    return Prompt(Path(name).stem, metadata.get("prompt", ""), {"embeds": embeds.contiguous()})


def _map(path: Path) -> mmap.mmap:
    with path.open("rb") as file:
        return mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY)


def _mapped(data: mmap.mmap, start: int = 0) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """The tensors of a .safetensors inside a mapped file. They stay on the disk until they are used, and the system can
    take their RAM back: thousands of encoded prompts are many GB."""
    size = int.from_bytes(data[start:start + 8], "little")
    header = json.loads(data[start + 8:start + 8 + size])
    metadata, tensors, body = header.pop("__metadata__", None) or {}, {}, start + 8 + size
    for name, info in header.items():
        dtype, (first, last) = _SAFETENSORS_DTYPES[info["dtype"]], info["data_offsets"]
        flat = (torch.frombuffer(data, dtype=dtype, count=(last - first) // dtype.itemsize, offset=body + first) if last > first
                else torch.empty(0, dtype=dtype))
        tensors[name] = flat.view(info["shape"])
    return tensors, metadata


def embedding_files(path: Path) -> int:
    if path.is_dir():
        return len(list(path.glob("*.safetensors")))
    if path.suffix.lower() == ".tar":
        with tarfile.open(path) as archive:
            return sum(1 for m in archive if m.isfile() and m.name.endswith(".safetensors"))
    return 1


def read_embeddings(params: dict[str, Any], resolve: Resolve) -> list[Prompt]:
    """The encoded prompts of a Text Embeddings node: a folder or .tar of .safetensors, one prompt per file."""
    raw = str(params.get("path") or "").strip()
    path = resolve(raw) if raw else None
    if path is None or not path.exists():
        raise FileNotFoundError(f"Text Embeddings: file or folder not found: '{raw}'")
    limit = int(params.get("limit") or 0) or None
    found = []
    if path.suffix.lower() == ".tar":
        with tarfile.open(path) as archive:  # mapped in place: nothing is unpacked
            members = sorted((m for m in archive if m.isfile() and m.name.endswith(".safetensors")), key=lambda m: m.name)
        whole = _map(path)
        found = [_embedding(member.name, *_mapped(whole, member.offset_data)) for member in members[:limit]]
    else:
        files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
        found = [_embedding(file.name, *_mapped(_map(file))) for file in files[:limit]]
    if not found:
        raise ValueError(f"Text Embeddings: no .safetensors files in '{raw}'.")
    return found


def save_embedding(folder: Path, index: int, prompt: Prompt) -> None:
    """Keep an encoded prompt, for a Text Embeddings node of a later training."""
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    save_file({"text": prompt.conditioning["embeds"].contiguous()}, str(folder / f"prompt_{index:05d}.safetensors"),
              metadata={"prompt": prompt.text})


def prompt_source(plan: CompiledPlan):
    """The node that gives the prompts of the model: Text Embeddings, or a Prompt Set (through a Text Encoder)."""
    nodes = plan.nodes_by_id
    model = next(n for n in nodes.values() if n.type == "dit_model")
    feeding = [nodes[e.source] for e in plan.edges if e.target == model.id and e.target_handle in ("conditioning", "text")]
    encoders = {n.id for n in feeding if n.type == "text_encoder"}
    feeding += [nodes[e.source] for e in plan.edges if e.target in encoders and e.target_handle == "text"]
    found = [n for n in feeding if n.type in ("text_embeddings", "prompt_set")]
    if len(found) != 1:
        raise ValueError("DMD2: connect a Text Embeddings node to the Text Cond input of the Generative Backbone, or a "
                         "Prompt Set to it through a Text Encoder" + (" (only one of them)." if found else "."))
    return found[0]
