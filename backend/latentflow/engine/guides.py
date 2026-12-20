"""Pairs every training image with its control / reference images.

References are files with the same name as their target, one per reference folder. The folders can be listed,
or found automatically: subfolders of the dataset (or of a listed folder) such as ``control_1``, ``control_2``
or ``ref_1`` become the reference slots, in number order."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from latentflow.engine.dataset_stream import IMAGE_EXTS, VIDEO_EXTS
from latentflow.engine.media import AUDIO_EXTS

#: guide modes with a working implementation
PAIRED_MODES = ("same_name_folder", "multi_control_folders")
_AUTO_NAME = re.compile(r"^(control|controls|ref|refs|reference|references|guide|guides)([ _-]?\d+)?$", re.IGNORECASE)


def _natural(path: Path) -> list:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def _has_media(folder: Path) -> bool:
    return any(f.is_file() and f.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS for f in folder.iterdir())


def _expand(folder: Path) -> list[Path]:
    """A folder that holds only subfolders stands for all of them."""
    if _has_media(folder):
        return [folder]
    inside = sorted((f for f in folder.iterdir() if f.is_dir() and _has_media(f)), key=_natural)
    return inside or [folder]


def guide_folders(params: dict[str, Any], resolve_path: Callable[[str], Path], dataset: Path | None = None) -> list[Path]:
    """One folder per reference slot, in slot order."""
    mode = str(params.get("guide_mode", "none"))
    if mode in ("none", "first_last_video_frames"):  # the keyframes come out of the target clip itself
        return []
    if mode not in PAIRED_MODES:
        raise RuntimeError(f"Dataset Loader: guide mode '{mode}' is not implemented yet. Use one of: {', '.join(PAIRED_MODES)}.")
    listed = [resolve_path(p.strip()) for p in str(params.get("guide_folder", "")).split(",") if p.strip()]
    if listed:
        missing = [str(f) for f in listed if not f.is_dir()]
        if missing:
            raise RuntimeError(f"Dataset Loader: guide folder not found: {', '.join(missing)}")
        folders = [found for folder in listed for found in _expand(folder)]
    else:
        folders = []
        if dataset is not None and dataset.is_dir():
            folders = sorted((f for f in dataset.iterdir() if f.is_dir() and _AUTO_NAME.match(f.name)), key=_natural)
            folders = [found for folder in folders for found in _expand(folder)]
        if not folders:
            raise RuntimeError("Dataset Loader: no reference folders. Put them inside the dataset as control_1, control_2 "
                               "(or ref_1, ref_2), or list them in 'Reference Folder(s)'.")
    return folders[:1] if mode == "same_name_folder" else folders


def find_guides(target: Path, folders: list[Path], optional: bool = False) -> tuple[Path, ...]:
    """One file per folder with the same name as the target; every folder must provide it.

    optional: reference folders after the first may lack the file (items then carry fewer references,
    e.g. one- and two-person clips in one dataset). The first folder and guide* folders stay required."""
    found = []
    for index, folder in enumerate(folders):
        extensions = IMAGE_EXTS | (VIDEO_EXTS | AUDIO_EXTS if target.suffix.lower() in VIDEO_EXTS else set())
        match = next((folder / f"{target.stem}{ext}" for ext in sorted(extensions) if (folder / f"{target.stem}{ext}").is_file()), None)
        if match is None:
            if optional and index > 0 and not folder.name.lower().startswith("guide"):
                continue
            raise RuntimeError(f"Dataset Loader: no guide for '{target.name}' in {folder}.")
        found.append(match)
    return tuple(found)
