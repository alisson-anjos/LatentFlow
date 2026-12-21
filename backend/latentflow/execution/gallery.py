"""Build per-item previews without sending entire tensors or image batches over telemetry."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import mkdtemp
from typing import Any, Callable
from urllib.parse import quote

import torch
from PIL import Image

from latentflow.engine.data_pipeline import Item
from latentflow.engine.media import media_kind
from latentflow.execution.core import Encoded, image_data_url


def _url(path: Path, endpoint: str = "image") -> str:
    return f"/api/dataset/{endpoint}?path={quote(str(path.resolve()), safe='')}"


def gallery_entry(item: Item, save_image: Callable[[Image.Image], str] | None = None) -> dict[str, str]:
    """Load originals lazily; render the graph's edited image when it differs."""
    kind = media_kind(item.path)
    entry = {"name": item.path.name, "caption": item.caption, "kind": kind}
    if kind == "image":
        if item.augment is None and item.bucket is None and not item.ops:
            entry["src"] = f"{_url(item.path)}&max_size=512"
        else:
            image, _ = item.render()
            entry.update(src=save_image(image) if save_image else image_data_url(image, 512),
                         size=f"{image.width}×{image.height}")
    elif kind in ("audio", "video"):
        entry["media_url"] = _url(item.path, "media")
        if kind == "video":
            entry["src"] = f"{_url(item.path)}&max_size=512"
    elif kind == "text":
        if item.caption:
            entry["text"] = item.caption[:4000]
        else:
            with item.path.open(encoding="utf-8", errors="replace") as text:
                entry["text"] = text.read(4000)
    return entry


def _tensor_description(tensor: torch.Tensor) -> str:
    return f"{list(tensor.shape)} · {tensor.dtype} · {tensor.device}"


def _latent_plane(tensor: torch.Tensor) -> Image.Image | None:
    """Display the first spatial plane of a latent, without claiming it is decoded RGB."""
    if tensor.ndim < 3 or not tensor.numel() or tensor.layout != torch.strided or tensor.is_quantized:
        return None
    plane = tensor.detach()[(0,) * (tensor.ndim - 2)]
    if plane.is_complex():
        plane = plane.abs()
    plane = plane.float().cpu().nan_to_num(nan=0, posinf=0, neginf=0)
    low, high = plane.amin(), plane.amax()
    pixels = ((plane - low) / (high - low).clamp(min=1e-8) * 255).clamp(0, 255).byte()
    return Image.fromarray(pixels.numpy())


def _json_text(value: Any) -> str:
    def summary(obj: Any) -> str:
        if isinstance(obj, torch.Tensor):
            return _tensor_description(obj)
        if isinstance(obj, Path):
            return str(obj)
        return f"<{type(obj).__name__}>"

    try:
        limit = 4000
        parts = []
        for part in json.JSONEncoder(ensure_ascii=False, indent=2, default=summary).iterencode(value):
            if len(part) > limit:
                return "".join(parts) + part[:limit] + "…"
            parts.append(part)
            limit -= len(part)
        return "".join(parts)
    except (TypeError, ValueError, RecursionError):
        return summary(value)


def preview_values(value: Any) -> list[Any]:
    """A stream or a batched spatial tensor contributes one page per sample."""
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, torch.Tensor) and value.ndim >= 4 and value.layout == torch.strided:
        return list(value.unbind())
    return [value]


def build_gallery(items: list[tuple[Any, str, bool]], workspace: Path) -> list[dict[str, str]]:
    folder: Path | None = None

    def save_image(image: Image.Image) -> str:
        nonlocal folder
        if folder is None:
            cache = workspace / "cache" / "data-preview"
            cache.mkdir(parents=True, exist_ok=True)
            folder = Path(mkdtemp(dir=cache))
        path = folder / f"{len(entries)}.webp"
        image = image.convert("RGB")
        image.thumbnail((512, 512))
        image.save(path, quality=82)
        return _url(path)

    from latentflow.training.language import Sequence
    entries: list[dict[str, str]] = []
    for index, (item, source, text_only) in enumerate(items, 1):
        entry = {"name": f"#{index}", "kind": "json"}
        if isinstance(item, Item):
            entry = ({"name": item.path.name, "kind": "text", "text": item.caption[:4000]} if text_only
                     else gallery_entry(item, save_image))
        elif isinstance(item, Sequence):
            entry.update(kind="text", spans=item.preview, size=str(len(item.ids)))
        elif isinstance(item, Encoded):
            entry.update(name=item.item.path.name, caption=item.item.caption, kind="tensor")
            entry["text"] = "\n".join(f"{key}: {_tensor_description(value) if isinstance(value, torch.Tensor) else _json_text(value)}"
                                      for key, value in item.tensors.items())
            latent = item.tensors.get("latent")
            if isinstance(latent, torch.Tensor) and (plane := _latent_plane(latent)) is not None:
                entry.update(src=save_image(plane), size="Latent · first spatial plane")
        elif isinstance(item, torch.Tensor):
            entry.update(kind="tensor", text=_tensor_description(item))
            if (plane := _latent_plane(item)) is not None:
                entry.update(src=save_image(plane), size="Tensor · first spatial plane")
        elif isinstance(item, Image.Image):
            entry.update(kind="image", src=save_image(item), size=f"{item.width}×{item.height}")
        elif isinstance(item, str):
            entry.update(kind="text", text=item[:4000])
        elif isinstance(item, (bool, int, float)):
            entry.update(kind="scalar", text=str(item))
        else:
            entry["text"] = _json_text(item)
        entries.append({**entry, "source": source})
    return entries
