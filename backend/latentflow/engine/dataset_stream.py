from __future__ import annotations

import base64
import io
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from latentflow.core.database import db_get_config, db_set_config, init_db

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}


@dataclass
class DatasetSelection:
    node_id: str | None = None
    source_uri: str = ""
    iteration_mode: str = "all_once"
    batch_size: int = 1
    total_in_folder: int = 0
    start_cursor: int = 0
    resume_cursor: bool = False
    files: list[Path] = field(default_factory=list)
    total_steps: int = 10

    def save_next_cursor(self, items_processed: int) -> int:
        if not self.node_id or not self.resume_cursor or self.total_in_folder <= 0:
            return self.start_cursor
        next_pos = (self.start_cursor + items_processed) % self.total_in_folder
        init_db()
        db_set_config(f"cursor:{self.node_id}", {"cursor": next_pos, "total": self.total_in_folder, "source_uri": self.source_uri})
        return next_pos


def get_dataset_cursor(node_id: str) -> dict[str, Any]:
    init_db()
    data = db_get_config(f"cursor:{node_id}")
    if isinstance(data, dict):
        return data
    return {"cursor": 0, "total": 0, "source_uri": ""}


def reset_dataset_cursor(node_id: str) -> dict[str, Any]:
    init_db()
    payload = {"cursor": 0, "total": 0, "source_uri": ""}
    db_set_config(f"cursor:{node_id}", payload)
    return payload


def _scan_local_files(source_uri: str, modality: str, sort_by: str, excluded: tuple[Path, ...] = ()) -> list[Path]:
    raw = (source_uri or "").strip()
    if not raw:
        return []
    p = Path(raw).expanduser()
    if not p.is_absolute():
        repo_root = Path(__file__).resolve().parents[3]
        candidate = repo_root / raw
        if candidate.exists():
            p = candidate
    if not p.exists() or not p.is_dir():
        return []

    allowed = {".txt", ".md", ".jsonl"} if modality == "text" else set()
    if modality in ("image", "mixed", "vlm_image_text"):
        allowed |= IMAGE_EXTS
    if modality in ("video", "mixed"):
        allowed |= VIDEO_EXTS

    hidden = {folder.resolve() for folder in excluded}  # reference folders inside the dataset are not targets
    files = [f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in allowed
             and not (hidden and hidden.intersection(f.resolve().parents))]
    if sort_by == "name_asc":
        files.sort(key=lambda f: str(f).lower())
    elif sort_by == "name_desc":
        files.sort(key=lambda f: str(f).lower(), reverse=True)
    elif sort_by == "modified_newest":
        files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    elif sort_by == "modified_oldest":
        files.sort(key=lambda f: f.stat().st_mtime)
    elif sort_by == "random":
        rng = random.Random(42)
        rng.shuffle(files)
    return files


def resolve_dataset_selection(node_id: str, params: dict[str, Any]) -> DatasetSelection:
    source_type = str(params.get("source_type", "local_folder"))
    source_uri = str(params.get("source_uri") or params.get("path") or "")
    modality = str(params.get("modality", "mixed"))
    iteration_mode = str(params.get("iteration_mode", "all_once"))
    item_limit = max(1, int(params.get("item_limit", 10)))
    start_index = max(0, int(params.get("start_index", 0)))
    sort_by = str(params.get("sort_by", "name_asc"))
    batch_size = max(1, int(params.get("batch_size", 1)))
    resume_cursor = bool(params.get("resume_cursor", False))

    excluded = tuple(Path(f) for f in params.get("exclude_folders", ()))
    all_files = _scan_local_files(source_uri, modality, sort_by, excluded) if source_type == "local_folder" else []
    total = len(all_files)

    effective_start = start_index
    if resume_cursor and total > 0:
        saved = get_dataset_cursor(node_id)
        if saved.get("source_uri") == source_uri:
            effective_start = int(saved.get("cursor", 0)) % total

    selected: list[Path] = []
    if total > 0:
        if iteration_mode == "all_once":
            selected = all_files
        elif iteration_mode == "first_n":
            selected = all_files[:item_limit]
        elif iteration_mode == "last_n":
            selected = all_files[-item_limit:]
        elif iteration_mode == "random_n":
            rng = random.Random()
            k = min(item_limit, total)
            selected = rng.sample(all_files, k)
        elif iteration_mode in ("range_slice", "fixed_count"):
            if effective_start < total:
                selected = all_files[effective_start : effective_start + item_limit]
            if len(selected) < item_limit and iteration_mode == "fixed_count" and total > 0:
                # wrap around if fixed_count crosses end of folder
                rem = item_limit - len(selected)
                selected.extend(all_files[:rem])
        elif iteration_mode == "continuous_loop":
            # every file, starting at the cursor; a trainer repeats the list until max_steps
            selected = [all_files[(effective_start + i) % total] for i in range(total)]
        else:
            raise ValueError(f"Unknown Dataset Loader iteration mode '{iteration_mode}'.")

        total_steps = max(1, math.ceil(len(selected) / batch_size))
    else:
        # Non-local or empty folder fallback: respect item_limit & batch_size cleanly
        total_items = item_limit if iteration_mode != "all_once" else 10
        total_steps = max(1, math.ceil(total_items / batch_size))

    return DatasetSelection(
        node_id=node_id,
        source_uri=source_uri,
        iteration_mode=iteration_mode,
        batch_size=batch_size,
        total_in_folder=total,
        start_cursor=effective_start,
        resume_cursor=resume_cursor,
        files=selected,
        total_steps=total_steps,
    )


def load_preview_for_file(path: Path, max_side: int = 256) -> tuple[str | None, dict[str, Any]]:
    """Loads a real image file as a base64 PNG thumbnail + metadata dict."""
    meta: dict[str, Any] = {"file": path.name, "ext": path.suffix.lower()}
    if path.suffix.lower() not in IMAGE_EXTS:
        meta["kind"] = "video"
        return None, meta
    try:
        with Image.open(path) as img:
            w, h = img.size
            meta["width"] = w
            meta["height"] = h
            meta["shape"] = f"[1, 3, {h}, {w}]"
            rgb = img.convert("RGB")
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/png;base64,{encoded}", meta
    except Exception:
        return None, meta
