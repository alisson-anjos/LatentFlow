"""Looking inside model files of the workspace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from latentflow.core import computer_browse
from latentflow.core.model_locations import resolve_readable
from latentflow.engine import model_cache
from latentflow.engine.model_formats import READERS, describe

router = APIRouter(prefix="/api/model-files", tags=["model files"])
_WORKSPACE = (Path(__file__).resolve().parents[3] / "workspace").resolve()


@router.get("/inspect")
def contents(path: str) -> dict[str, Any]:
    """Structure and metadata of a model file given relative to the workspace, or by its absolute path in a model
    location or another folder the file browser can open (read-only; the name and suffix are those of the path asked
    for, as HF cache blobs have none)."""
    # a model location, or any other folder of the machine opened read-only in the file browser: only the
    # structure is read (headers; the PyTorch reader never runs code from the file)
    external = resolve_readable(path) or computer_browse.resolve(path)
    target = external.requested if external else (_WORKSPACE / path).resolve()
    if not (external or target.is_relative_to(_WORKSPACE)) or target.suffix.lower() not in READERS or not target.is_file():
        raise HTTPException(status_code=404, detail="Model file not found.")
    try:
        return describe(target)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/cache")
def cache() -> dict[str, Any]:
    """Models downloaded from Hugging Face, with their size and the space left on that disk."""
    return model_cache.overview()


@router.get("/cached-weights")
def cached_weights() -> list[dict[str, str]]:
    """Selectable safetensors files from the server's Hugging Face model cache."""
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.constants import HF_HUB_CACHE

    root = Path(HF_HUB_CACHE).resolve()
    if not root.is_dir():
        return []
    weights = [
        {"repo": repo.repo_id, "name": file.file_path.relative_to(revision.snapshot_path).as_posix(),
         "path": str(file.file_path)}
        for repo in scan_cache_dir(root).repos if repo.repo_type == "model"
        for revision in repo.revisions
        for file in revision.files
        if file.file_path.suffix.lower() == ".safetensors" and file.blob_path.resolve().is_relative_to(root)
    ]
    return sorted(weights, key=lambda file: (file["repo"].casefold(), file["name"].casefold(), file["path"]))


@router.delete("/cache")
def delete_cached(repo: str, repo_type: str = "model") -> dict[str, Any]:
    """Remove one downloaded model; it is downloaded again when a workflow needs it."""
    from latentflow.main import trainer

    if trainer.status == "running":
        raise HTTPException(status_code=409, detail="A run is active: stop it or wait before deleting models.")
    try:
        return {"freed_bytes": model_cache.remove(repo, repo_type)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"{repo} is not in the cache.") from exc
