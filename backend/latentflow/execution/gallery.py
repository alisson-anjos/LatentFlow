"""Builds the per-item entries a preview node can step through."""

from __future__ import annotations

from urllib.parse import quote

from latentflow.engine.data_pipeline import Item, representative_frame
from latentflow.engine.dataset_stream import IMAGE_EXTS
from latentflow.execution.core import image_data_url

MAX_RENDERED = 64  # items that must be rendered and sent inline (augmented, bucketed, video)
MAX_ENTRIES = 1000


def gallery_entry(item: Item) -> dict[str, str]:
    """Untouched images are loaded lazily by URL; anything the graph changed is rendered inline."""
    entry = {"name": item.path.name, "caption": item.caption}
    if item.path.suffix.lower() in IMAGE_EXTS:
        if item.augment is None and item.bucket is None and not item.ops:
            entry["src"] = f"/api/dataset/image?path={quote(str(item.path.resolve()), safe='')}&max_size=512"
        else:
            image, _ = item.render()
            entry.update(src=image_data_url(image, 512), size=f"{image.width}×{image.height}")
    else:
        entry["src"] = image_data_url(representative_frame(item.path), 512)
        entry["size"] = "video (first frame)"
    return entry


def build_gallery(items: list[Item]) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    rendered = 0
    for item in items[:MAX_ENTRIES]:
        inline = item.augment is not None or item.bucket is not None or bool(item.ops) or item.path.suffix.lower() not in IMAGE_EXTS
        if inline and rendered >= MAX_RENDERED:
            break
        rendered += inline
        entries.append(gallery_entry(item))
    return entries
