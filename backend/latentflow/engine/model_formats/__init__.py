"""What is inside a model file, read from headers and graph descriptions: no weight is loaded and nothing in
the file is ever executed."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from latentflow.engine.model_formats import gguf, numpy_files, onnx, safetensors, torch_checkpoint
from latentflow.engine.model_formats.common import report

#: file extension -> reader
READERS: dict[str, Callable[[Path], dict[str, Any]]] = {
    ".safetensors": safetensors.read, ".sft": safetensors.read,
    ".gguf": gguf.read,
    ".onnx": onnx.read,
    ".pt": torch_checkpoint.read, ".pth": torch_checkpoint.read, ".ckpt": torch_checkpoint.read, ".bin": torch_checkpoint.read,
    ".npy": numpy_files.read, ".npz": numpy_files.read,
}


def describe(path: Path) -> dict[str, Any]:
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"No viewer for {path.suffix or 'this'} files; supported: {', '.join(READERS)}.")
    try:
        return report(path, **reader(path))
    except ValueError:
        raise
    except Exception as exc:  # a damaged or unexpected file must not break the page
        raise ValueError(f"Could not read {path.name}: {exc}") from exc


__all__ = ["READERS", "describe"]
