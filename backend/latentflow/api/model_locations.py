"""Model locations in Settings, and read-only browsing inside them for the file browser."""

from __future__ import annotations

import stat
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from latentflow.core import computer_browse
from latentflow.core import model_file_fetch as file_fetch
from latentflow.core import model_file_map as file_map
from latentflow.core import model_locations as registry

router = APIRouter(prefix="/api/model-locations", tags=["model locations"])


class LocationIn(BaseModel):
    name: str = Field(default="", max_length=200)
    path: str = Field(max_length=4096)
    kind: str = "folder"
    enabled: bool = True


class LocationsIn(BaseModel):
    locations: list[LocationIn] = Field(default_factory=list)


class CheckIn(BaseModel):
    path: str = Field(max_length=4096)


class FileIn(BaseModel):
    repo: str = Field(max_length=200)
    key: str = Field(default="", max_length=300)
    path: str | None = Field(default=None, max_length=4096)  # None forgets the entry


def _overview() -> dict[str, Any]:
    return {"locations": registry.list_locations(guess=True), "locked": registry.is_locked(), "kinds": list(registry.KINDS)}


@router.get("")
def get_locations() -> dict[str, Any]:
    return _overview()


@router.put("")
def put_locations(req: LocationsIn) -> dict[str, Any]:
    """Replace the user's locations; the operator's (environment) locations are not part of it."""
    if registry.is_locked():
        raise HTTPException(status_code=403, detail="Model locations are fixed by the server administrator.")
    errors = registry.save_user_locations([item.model_dump() for item in req.locations])
    if errors:
        raise HTTPException(status_code=400, detail={"message": "Some locations cannot be used.", "errors": errors})
    return _overview()


@router.get("/presets")
def presets() -> dict[str, Any]:
    return {"presets": registry.detect_presets()}


@router.post("/check")
def check(req: CheckIn) -> dict[str, Any]:
    """Whether one typed folder can be a location; nothing is listed."""
    path, reason = registry.validate_path(req.path)
    if path is None:
        return {"ok": False, "reason": reason, "path": None, "name": None, "kind": None}
    return {"ok": True, "reason": None, "path": str(path), "name": registry.default_name(path),
            "kind": registry.guess_kind(path)}


# ---- which local file stands in for which model file (workspace/local_files.json) ----

def _files_editable() -> None:
    if registry.is_locked():
        raise HTTPException(status_code=403, detail="Model locations are fixed by the server administrator.")


@router.get("/files")
def get_files(scan: bool = False) -> dict[str, Any]:
    """The known model files and what each is mapped to; `scan` also looks for matches in the locations."""
    return file_map.overview(scan=scan)


@router.put("/files")
def put_file(req: FileIn) -> dict[str, Any]:
    _files_editable()
    reason = file_map.set_entry(req.repo, req.key, req.path)
    if reason:
        raise HTTPException(status_code=400, detail=reason)
    return file_map.overview()


@router.post("/files/auto")
def auto_map_files() -> dict[str, Any]:
    """Map every unmapped known model file to its best match in the locations; existing entries are kept."""
    _files_editable()
    try:
        added = file_map.auto_map()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {**file_map.overview(scan=True), "added": added}


class DownloadIn(BaseModel):
    repo: str = Field(max_length=200)
    key: str = Field(default="", max_length=300)


@router.post("/files/download")
def download_file(req: DownloadIn) -> dict[str, Any]:
    """Download one of the known model files into the Hugging Face cache, in the background. Progress is in the
    `download` field of GET /files."""
    slot = file_fetch.slot_of(req.repo, req.key)
    if slot is None:
        raise HTTPException(status_code=400, detail="This is not one of the known model files.")
    if not file_fetch.start(slot):
        raise HTTPException(status_code=409, detail="This file is already being downloaded.")
    return file_map.overview()


# ---- used by /api/fs/browse in main.py ----

def browse(path: str, workspace_shortcuts: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """(shortcuts with one per present enabled location, the browse response for an absolute path inside a location
    or None to let the workspace handle it). Paths in that response are absolute; entries whose real target is
    outside every location are skipped."""
    roots = registry.readable_roots()
    shortcuts = workspace_shortcuts + [
        {"label": loc["name"], "rel": str(root), "location_id": loc["id"], "read_only": True}
        for root, loc in sorted(roots, key=lambda pair: pair[1]["name"].casefold())] + computer_browse.shortcuts()
    rules = computer_browse.Rules()
    hit = registry.resolve_readable(path, roots)
    if hit is None:  # anywhere else on the machine, read-only, when allowed
        hit = computer_browse.resolve(path, rules)
        if hit is None:
            return shortcuts, None
        while not hit.resolved.is_dir():  # a file, or a path not written yet: the nearest folder above it
            parent = computer_browse.resolve(str(hit.requested.parent), rules)
            if parent is None or parent.requested == hit.requested:
                return shortcuts, None
            hit = parent
    if not hit.resolved.is_dir():  # a file: open the folder it is listed in (an HF snapshot, not blobs/)
        hit = registry.resolve_readable(str(hit.requested.parent), roots) or hit
    computer = hit.location is computer_browse.LOCATION
    folder, root = (hit.requested, hit.root) if computer else (hit.resolved, hit.root)
    while folder != root and not folder.is_dir():
        folder = folder.parent
    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    try:
        for entry in folder.iterdir():
            if entry.name.startswith(".") or entry.suffix.lower() == ".db":
                continue
            try:
                st = entry.stat()
                real = entry.resolve(strict=True)
                inside = (rules.allows(real) and rules.allows(entry)) if computer else registry.root_of(real, roots) is not None
            except Exception:
                continue
            if not inside:
                continue
            item: dict[str, Any] = {"name": entry.name, "rel_path": str(entry), "workspace_path": str(entry),
                                    "abs_path": str(entry), "modified_at": st.st_mtime}
            if stat.S_ISDIR(st.st_mode):
                dirs.append(item)
            elif stat.S_ISREG(st.st_mode):
                files.append({**item, "size_mb": round(st.st_size / (1024 * 1024), 2)})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to list directory: {exc}")
    dirs.sort(key=lambda item: item["name"].lower())
    files.sort(key=lambda item: item["name"].lower())
    return shortcuts, {
        "current_rel": str(folder),
        "workspace_path": str(folder),
        "parent_rel": None if folder == root or (computer and not rules.allows(folder.parent)) else str(folder.parent),
        "shortcuts": shortcuts,
        "dirs": dirs[:200],
        "files": files[:300],
        "read_only": True,
        "abs_path": str(folder),
        "location_id": hit.location["id"],
        "location_name": hit.location["name"],
        "location_root": str(root),
    }

