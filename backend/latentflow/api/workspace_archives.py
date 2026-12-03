"""Unpacking a zip that was uploaded into the workspace, on request (uploads keep the zip as it is)."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()


class ExtractRequest(BaseModel):
    path: str
    #: also delete the zip once everything is out
    remove_archive: bool = False


def _free_name(folder: Path) -> Path:
    candidate, index = folder, 2
    while candidate.exists():
        candidate = folder.with_name(f"{folder.name}_{index}")
        index += 1
    return candidate


def extract_into_sibling(archive: Path, workspace: Path) -> tuple[Path, int]:
    """Unpacks ``archive`` into a new folder beside it, named after it; nothing may land outside that folder."""
    if not zipfile.is_zipfile(archive):
        raise ValueError(f"{archive.name} is not a zip archive.")
    target = _free_name(archive.with_suffix(""))
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        needed = sum(m.file_size for m in members)
        free = shutil.disk_usage(archive.parent).free
        if needed > free:
            raise ValueError(f"Not enough disk space: the contents need {needed / 1024**3:.1f} GB, {free / 1024**3:.1f} GB free.")
        root = target.resolve()
        count = 0
        for member in members:
            destination = (target / member.filename).resolve()
            if not destination.is_relative_to(root) or not destination.is_relative_to(workspace):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, destination.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return target, count


@router.post("/api/fs/extract")
def extract_workspace_zip(req: ExtractRequest) -> dict[str, Any]:
    from latentflow.main import WORKSPACE_DIR, _resolve_workspace_subpath

    workspace = WORKSPACE_DIR.resolve()
    archive = _resolve_workspace_subpath(req.path)
    if not archive.is_file() or archive.suffix.lower() != ".zip":
        raise HTTPException(status_code=400, detail="Choose a .zip file of the workspace.")
    try:
        folder, count = extract_into_sibling(archive, workspace)
    except (ValueError, zipfile.BadZipFile) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if req.remove_archive:
        archive.unlink(missing_ok=True)
    rel = str(folder.relative_to(workspace)).replace("\\", "/")
    return {"status": "extracted", "files": count, "rel_path": rel, "workspace_path": f"./workspace/{rel}"}
