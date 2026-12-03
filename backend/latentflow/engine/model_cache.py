"""The Hugging Face download cache: what is in it, how big it is, and removing a model."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any


def _scan():
    from huggingface_hub import scan_cache_dir

    return scan_cache_dir()


def overview() -> dict[str, Any]:
    from huggingface_hub.constants import HF_HUB_CACHE

    folder = Path(HF_HUB_CACHE)
    probe = folder
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    disk = shutil.disk_usage(probe)
    models: list[dict[str, Any]] = []
    if folder.is_dir():
        for repo in _scan().repos:
            files = sorted({f.file_name for revision in repo.revisions for f in revision.files})
            models.append({"id": repo.repo_id, "type": repo.repo_type, "bytes": repo.size_on_disk, "files": files[:60],
                           "file_count": len(files), "last_used": repo.last_accessed})
    models.sort(key=lambda m: -m["bytes"])
    return {"folder": str(folder), "free_bytes": disk.free, "total_bytes": disk.total,
            "cached_bytes": sum(m["bytes"] for m in models), "models": models}


def remove(repo_id: str, repo_type: str = "model") -> int:
    """Delete every cached revision of one repository; returns the bytes freed."""
    info = _scan()
    hashes = [revision.commit_hash for repo in info.repos if repo.repo_id == repo_id and repo.repo_type == repo_type
              for revision in repo.revisions]
    if not hashes:
        raise KeyError(repo_id)
    plan = info.delete_revisions(*hashes)
    plan.execute()
    return plan.expected_freed_size
