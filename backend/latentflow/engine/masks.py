"""Loss masks: which part of a training picture the loss looks at.

A mask is a greyscale picture (white = train, black = ignore) with the same name as its target, in a mask folder,
or the alpha channel of the target itself. A mask follows every geometric step of its target (operations that crop,
resize, flip or rotate, the augmentation draw and the bucket fit) and none of the colour steps, so it always lies on
the same pixels as the picture that is encoded."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageOps

from latentflow.engine.dataset_stream import IMAGE_EXTS, VIDEO_EXTS

#: where a Dataset Loader finds the masks
MASK_SOURCES = ("none", "mask_folder", "alpha_channel")
DEFAULT_FOLDER = "masks"


def mask_folder(params: dict[str, Any], resolve_path: Callable[[str], Path], dataset: Path) -> Path | None:
    """The folder that holds the masks, or None when the loader uses none (or reads the alpha channel)."""
    if str(params.get("mask_source", "none") or "none") != "mask_folder":
        return None
    raw = str(params.get("mask_folder", "") or "").strip()
    folder = dataset / (raw or DEFAULT_FOLDER)  # a bare name is a subfolder of the dataset
    if raw and not folder.is_dir():
        folder = resolve_path(raw)
    if not folder.is_dir():
        raise RuntimeError(f"Dataset Loader: mask folder not found: {folder}. Put the masks in a '{DEFAULT_FOLDER}' "
                           "subfolder of the dataset, or give the folder in 'Mask Folder'.")
    return folder


def find_mask(target: Path, folder: Path) -> Path | None:
    """The picture in ``folder`` named like ``target`` (any image type), also ``name_mask.png``."""
    for stem in (target.stem, f"{target.stem}_mask"):
        for ext in sorted(IMAGE_EXTS):
            candidate = folder / f"{stem}{ext}"
            if candidate.is_file():
                return candidate
    return None


def _geometric(applied) -> bool:
    from latentflow.transforms.geometry import _Geometry

    return isinstance(applied.operation, _Geometry)


def render_mask(item) -> Image.Image | None:
    """The item's mask ("L", white = train) on the exact pixels its picture is rendered to, or None without one."""
    if item.mask is None:
        return None
    if Path(item.mask) == Path(item.path):  # the alpha channel of the picture as the graph renders it
        if item.path.suffix.lower() not in IMAGE_EXTS:
            return None
        picture, _ = item.render()
        return picture.getchannel("A") if picture.mode == "RGBA" else None
    with Image.open(item.mask) as source:
        mask = source.convert("L")
    if item.path.suffix.lower() in VIDEO_EXTS:
        from latentflow.engine.data_pipeline import media_size

        size = media_size(item.path)
    else:
        with Image.open(item.path) as picture:
            size = picture.size
    if mask.size != size:
        mask = mask.resize(size, Image.Resampling.BILINEAR)
    # operations work on RGB; a mask keeps only the geometric ones, each with the random draw its target made
    mask = mask.convert("RGB")
    for index, applied in enumerate(item.ops):
        if _geometric(applied):
            mask = applied.operation.apply(mask, applied.values(), random.Random(item.draw_seed * 1009 + index))
    if item.augment is not None and item.path.suffix.lower() in IMAGE_EXTS:
        from latentflow.engine.dataset_forge import apply_dataset_augment

        mask, _ = apply_dataset_augment(mask, {**item.augment, "color_jitter": 0.0}, target_size=item.size,
                                        rng=random.Random(item.seed))
    if item.bucket and mask.size != tuple(item.bucket):
        mask = ImageOps.fit(mask, tuple(item.bucket), method=Image.Resampling.BILINEAR)
    return mask.convert("L")


def coverage(mask: Image.Image) -> float:
    """Share of the picture the mask trains on, 0 to 1."""
    histogram = mask.histogram()
    return sum(level * count for level, count in enumerate(histogram)) / (255.0 * max(1, sum(histogram)))


def non_target_folders(params: dict[str, Any], resolve_path: Callable[[str], Path], dataset: Path) -> list[Path]:
    """Reference and mask folders of a Dataset Loader: they may sit inside the dataset, but are never targets."""
    from latentflow.engine.guides import guide_folders

    found = guide_folders(params, resolve_path, dataset)
    masks = mask_folder(params, resolve_path, dataset)
    return [*found, *([masks] if masks else [])]
