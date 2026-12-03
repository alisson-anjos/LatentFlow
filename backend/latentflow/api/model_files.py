"""Looking inside model files of the workspace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from latentflow.engine import model_cache
from latentflow.engine.model_formats import READERS, describe

router = APIRouter(prefix="/api/model-files", tags=["model files"])
_WORKSPACE = (Path(__file__).resolve().parents[3] / "workspace").resolve()


@router.get("/inspect")
def contents(path: str) -> dict[str, Any]:
    """Structure and metadata of a model file given relative to the workspace."""
    target = (_WORKSPACE / path).resolve()
    if not target.is_relative_to(_WORKSPACE) or target.suffix.lower() not in READERS or not target.is_file():
        raise HTTPException(status_code=404, detail="Model file not found in the workspace.")
    try:
        return describe(target)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/cache")
def cache() -> dict[str, Any]:
    """Models downloaded from Hugging Face, with their size and the space left on that disk."""
    return model_cache.overview()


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
