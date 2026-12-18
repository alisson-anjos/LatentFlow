"""Previews of dataset files for the browser: stills, playable media and caption / guide metadata."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from PIL import Image

from latentflow.core import computer_browse
from latentflow.core.model_locations import resolve_readable
from latentflow.engine.media import media_kind, still_image

router = APIRouter(prefix="/api/dataset", tags=["dataset media"])
_REPO_ROOT = Path(__file__).resolve().parents[3]
_WORKSPACE_ROOT = (_REPO_ROOT / "workspace").resolve()
_DATASETS_ROOT = (_REPO_ROOT / "datasets").resolve()


def _is_allowed_dataset_path(resolved: Path) -> bool:
    """Allow files strictly inside workspace/, datasets/, an enabled read-only model location or another folder of
    the machine that may be browsed."""
    if resolved.is_relative_to(_WORKSPACE_ROOT) or resolved.is_relative_to(_DATASETS_ROOT):
        return True
    if resolve_readable(str(resolved)) is not None:
        return True
    return computer_browse.resolve(str(resolved)) is not None and computer_browse.readable_file(resolved)


def _existing(path: str, kinds: tuple[str, ...]) -> Path:
    raw = Path(path).expanduser()
    if not raw.is_absolute():
        raw = _REPO_ROOT / raw
    try:
        p = raw.resolve(strict=True)
    except OSError as exc:
        raise HTTPException(status_code=404, detail="Dataset file not found") from exc
    if not _is_allowed_dataset_path(p) or not p.is_file() or media_kind(p) not in kinds:
        raise HTTPException(status_code=404, detail="Dataset file not found")
    return p


@router.get("/image")
def get_dataset_image(path: str, max_size: int = 768):
    """A light WebP of an image, or of the first frame of a video."""
    p = _existing(path, ("image", "video"))
    side = min(max_size if max_size > 0 else 1600, 1600)
    try:
        picture = still_image(p).convert("RGB")
        picture.thumbnail((side, side), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        picture.save(buffer, format="WEBP", quality=82, method=4)
    except Exception as exc:
        if media_kind(p) == "image":
            return FileResponse(str(p))
        raise HTTPException(status_code=422, detail=f"No frame could be decoded: {exc}") from exc
    return Response(content=buffer.getvalue(), media_type="image/webp", headers={"Cache-Control": "public, max-age=3600"})


@router.get("/media")
def get_dataset_media(path: str) -> FileResponse:
    """The original video or audio file, for playback."""
    return FileResponse(str(_existing(path, ("video", "audio"))))


@router.get("/artifact")
def get_dataset_artifact(path: str) -> dict[str, Any]:
    """Preview URLs (target and paired source), the full caption or text, and file metadata."""
    p = _existing(path, ("image", "video", "audio", "text"))
    kind = media_kind(p)
    width = height = 0
    if kind in ("image", "video"):
        try:
            width, height = still_image(p).size
        except Exception:
            pass
    caption_file = p if kind == "text" else p.with_suffix(".txt")
    caption = ""
    if caption_file.is_file():
        try:
            cap_resolved = caption_file.resolve(strict=True)
            if _is_allowed_dataset_path(cap_resolved):
                caption = cap_resolved.read_text(encoding="utf-8", errors="ignore")[:20000].strip()
        except OSError:
            pass

    source: Path | None = None
    sources = p.parent.parent / "sources"
    if sources.is_dir():
        candidates = (sources / f"{p.stem}{ext}" for ext in (p.suffix, ".png", ".jpg", ".jpeg", ".webp"))
        for c in candidates:
            if c.is_file():
                try:
                    c_res = c.resolve(strict=True)
                    if _is_allowed_dataset_path(c_res):
                        source = c_res
                        break
                except OSError:
                    continue

    def url(route: str, file: Path, extra: str = "") -> str:
        return f"/api/dataset/{route}?path={quote(str(file), safe='')}{extra}"

    return {
        "filename": p.name,
        "path": str(p),
        "kind": kind,
        "width": width,
        "height": height,
        "size_kb": round(p.stat().st_size / 1024.0, 1),
        "caption": caption,
        "image_url": url("image", p, "&max_size=768") if kind in ("image", "video") else None,
        "media_url": url("media", p) if kind in ("video", "audio") else None,
        "source_url": url("image", source, "&max_size=768") if source else None,
        "source_name": source.name if source else None,
    }
