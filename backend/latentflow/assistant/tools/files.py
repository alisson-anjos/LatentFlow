"""Finding the person's data in the workspace and reading or writing small text files there."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from latentflow.assistant.tools.base import Tool, text
from latentflow.assistant.tools.studio import call
from latentflow.core.node_validator import IMAGE_EXTS, VIDEO_EXTS


def _workspace() -> Path:
    from latentflow.main import WORKSPACE_DIR

    return WORKSPACE_DIR


def search(root: Path, query: str, limit: int = 30) -> list[dict[str, Any]]:
    """Folders under ``root`` that hold media, those whose path matches the words of ``query`` first."""
    words = [w for w in query.lower().split() if w]
    found = []
    for folder in [root, *(p for p in root.rglob("*") if p.is_dir())]:
        relative = folder.relative_to(root).as_posix()
        if any(part.startswith(".") for part in relative.split("/") if part != ".") or relative.startswith("cache"):
            continue
        files = [f for f in folder.iterdir() if f.is_file()]
        images = sum(f.suffix.lower() in IMAGE_EXTS for f in files)
        videos = sum(f.suffix.lower() in VIDEO_EXTS for f in files)
        score = sum(w in relative.lower() for w in words)
        if images or videos or score:
            found.append({"path": f"./workspace/{relative}" if relative != "." else "./workspace", "images": images, "videos": videos,
                          "captions": sum(f.suffix.lower() == ".txt" for f in files), "matches": score})
    found.sort(key=lambda f: (-f["matches"], -(f["images"] + f["videos"])))
    return found[:limit]


async def find_data(query: str = "") -> Any:
    return search(_workspace(), query) or "No folder with images or videos in the workspace yet. They can be dragged onto the canvas."


async def browse(path: str = "", offset: int = 0, limit: int = 300, q: str = "", sort: str = "", only: str = "") -> Any:
    params: dict[str, Any] = {"path": path}
    if offset:
        params["offset"] = int(offset)
    if limit and limit != 300:
        params["limit"] = int(limit)
    if q:
        params["q"] = q
    if sort:
        params["sort"] = sort
    if only:
        params["only"] = only
    return await call("GET", "/api/fs/browse", params=params)


async def read_file(path: str) -> Any:
    return await call("GET", "/api/fs/preview", params={"path": path})


async def write_file(path: str, content: str) -> Any:
    return await call("POST", "/api/fs/write", {"path": path, "content": content})


FILE_TOOLS = [
    Tool("find_data", "Find dataset folders in the workspace by words of their name or path; says how many images, videos and captions.",
         {"query": text("Words describing the folder; empty lists the biggest")}, find_data),
    Tool("browse_files", "List one folder of the workspace, or read-only any folder of the machine by its absolute path. "
         "Supports pagination (offset/limit) and name/kind filtering (q, sort, only).",
         {"path": text("Path relative to the workspace, or an absolute path"),
          "offset": {"type": "integer", "description": "Optional pagination offset"},
          "limit": {"type": "integer", "description": "Optional max files to return (default 300)"},
          "q": text("Optional substring filter on names"),
          "sort": text("Optional sort field: name, size, or mtime"),
          "only": text("Optional entry filter: all, dirs, files, or media")}, browse),
    Tool("read_file", "Read a text file of the workspace (captions, configs).", {"path": text("Path relative to the workspace")},
         read_file, ("path",)),
    Tool("write_file", "Create or overwrite a text file of the workspace.",
         {"path": text("Path relative to the workspace"), "content": text("Whole file content")}, write_file, ("path", "content"), action=True),
]
