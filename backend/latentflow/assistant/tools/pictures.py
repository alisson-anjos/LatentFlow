"""Looking at pictures: files of a dataset and samples of a run. Only offered when the person allows pictures to be
sent to the model."""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path
from typing import Any

from PIL import Image

from latentflow.assistant.tools.base import Pictured, Tool, text
from latentflow.assistant.tools.studio import call
from latentflow.core.node_validator import IMAGE_EXTS, VIDEO_EXTS

SIDE, MOST = 448, 8


def thumbnail(picture: Image.Image) -> str:
    picture = picture.convert("RGB")
    picture.thumbnail((SIDE, SIDE))
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def open_data_url(url: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def _inside_workspace(path: str) -> Path:
    from latentflow.main import WORKSPACE_DIR

    root = WORKSPACE_DIR.resolve()
    relative = path.removeprefix("./").removeprefix("workspace/").strip("/") if path not in ("", "./workspace") else ""
    target = (root / relative).resolve()
    if not target.is_relative_to(root) or not target.exists():
        raise RuntimeError(f"Not found in the workspace: {path}. Use find_data to locate folders.")
    return target


def _from_files(path: str, count: int) -> Pictured:
    from latentflow.vlm.frames import pictures_of

    target = _inside_workspace(path)
    media = [target] if target.is_file() else sorted(
        f for f in target.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS)
    if not media:
        raise RuntimeError(f"No images or videos directly in {path}.")
    wanted = max(1, min(count, MOST))
    chosen = media[:: max(1, len(media) // wanted)][:wanted]
    images, lines = [], []
    for number, file in enumerate(chosen, start=1):
        images.append(thumbnail(pictures_of(file, 1)[0]))
        caption = file.with_suffix(".txt")
        said = caption.read_text(encoding="utf-8", errors="ignore").strip()[:300] if caption.is_file() else "(no caption)"
        lines.append(f"Picture {number}: {file.name} | caption: {said}")
    return Pictured(f"{len(chosen)} of {len(media)} files shown.\n" + "\n".join(lines), images)


async def view_files(path: str, count: int = 4) -> Any:
    return await asyncio.to_thread(_from_files, path, count)


async def view_samples(run_id: str, count: int = 4) -> Any:
    run = await call("GET", f"/api/runs/{run_id}")
    found = [s for s in run.get("samples") or [] if str(s.get("image", "")).startswith("data:image")]
    if not found:
        raise RuntimeError("This run saved no sample pictures (add a Validation Sampler, or sampling was off).")
    wanted = max(1, min(count, MOST))
    chosen = found[-wanted:] if wanted > 1 else found[-1:]
    images = [thumbnail(open_data_url(s["image"])) for s in chosen]
    lines = [f"Picture {n}: step {s.get('step')} | prompt: {str(s.get('prompt', ''))[:200]}" for n, s in enumerate(chosen, start=1)]
    return Pictured("\n".join(lines), images)


_COUNT = {"type": "integer", "description": f"How many, at most {MOST}"}


def picture_tools(settings: dict[str, Any]) -> list[Tool]:
    if not settings.get("vision"):
        return []
    return [
        Tool("view_data", "LOOK at images (or video frames) of a workspace folder or file, with their captions.",
             {"path": text("Folder or file in the workspace"), "count": _COUNT}, view_files, ("path",)),
        Tool("view_samples", "LOOK at the sample pictures a run produced.", {"run_id": text("Run id"), "count": _COUNT},
             view_samples, ("run_id",)),
    ]
