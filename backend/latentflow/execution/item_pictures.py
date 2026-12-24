"""What one dataset item looks like as it leaves a node: the target and its guides, with the operations it carries so far."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageOps

from latentflow.engine.data_pipeline import Item
from latentflow.engine.media import media_kind
from latentflow.engine.video import frame_at
from latentflow.execution.core import image_data_url

#: a guide this close to the shape of its target is fitted to the same bucket; any other keeps its own shape
_SAME_SHAPE = 0.02


def source_picture(path: Path, seconds: float = 0.0) -> Image.Image:
    if media_kind(path) == "video":
        return frame_at(path, seconds)
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def item_pictures(item: Item, seconds: float | None = None, sources: dict[Path, Image.Image] | None = None,
                  max_side: int = 240) -> tuple[str | None, list[dict[str, str]]]:
    """(target, guides) as data URLs. ``seconds`` is the moment shown of a clip (its start by default); ``sources``
    keeps the decoded files, so the nodes of one graph read each file once. A file that cannot be shown keeps its name."""
    moment = item.start if seconds is None else seconds
    sources = {} if sources is None else sources
    at_moment = replace(item, start=moment)

    def shown(path: Path, guides: bool) -> Image.Image:
        if path not in sources:
            sources[path] = source_picture(path, moment)
        return at_moment.video_transform(guides=guides)(sources[path].copy())

    target = shape = None
    if media_kind(item.path) in ("image", "video"):
        try:
            picture = shown(item.path, False)
            shape = picture.width / picture.height
            target = image_data_url(ImageOps.fit(picture, item.bucket, Image.Resampling.LANCZOS) if item.bucket else picture, max_side)
        except Exception:
            pass  # a preview must not stop the graph
    entries = []
    for index, path in enumerate(item.guides, 1):
        kind, src = media_kind(path), ""
        if kind in ("image", "video"):
            try:
                picture = shown(path, True)
                if item.bucket and shape and abs(picture.width / picture.height / shape - 1) <= _SAME_SHAPE:
                    picture = ImageOps.fit(picture, item.bucket, Image.Resampling.LANCZOS)
                src = image_data_url(picture, max_side)
            except Exception:
                pass
        entries.append({"label": f"Input {index}", "kind": kind, "src": src, "filename": path.name, "folder": path.parent.name})
    return target, entries
