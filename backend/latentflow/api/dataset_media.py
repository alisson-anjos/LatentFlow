"""Previews of dataset files for the browser: stills, playable media and caption / guide metadata."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from PIL import Image

from latentflow.engine.media import media_kind, still_image

router = APIRouter(prefix="/api/dataset", tags=["dataset media"])
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _existing(path: str, kinds: tuple[str, ...]) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = _REPO_ROOT / p
    if not p.is_file() or media_kind(p) not in kinds:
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
    caption = caption_file.read_text(encoding="utf-8", errors="ignore")[:20000].strip() if caption_file.is_file() else ""

    source: Path | None = None
    sources = p.parent.parent / "sources"
    if sources.is_dir():
        candidates = (sources / f"{p.stem}{ext}" for ext in (p.suffix, ".png", ".jpg", ".jpeg", ".webp"))
        source = next((c for c in candidates if c.is_file()), None)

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
