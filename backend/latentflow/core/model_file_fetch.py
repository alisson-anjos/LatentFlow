"""Downloading one known model file ahead of time, from Settings: the same fetch a model makes when it loads, so the
file lands in the Hugging Face cache and is found there later. Jobs live in memory; a download cannot be stopped."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from latentflow.core.model_file_map import SLOTS, Slot
from latentflow.models.common import download_watch, downloads

_JOBS: dict[tuple[str, str], dict[str, Any]] = {}
_LOCK = threading.Lock()


def slot_of(repo: str, key: str) -> Slot | None:
    return next((slot for slot in SLOTS if (slot.repo, slot.key) == (repo, key.strip("/"))), None)


def _is_file(slot: Slot) -> bool:
    return slot.key.endswith(".safetensors")


def cached(slot: Slot) -> bool:
    """Whether the Hugging Face cache already holds the file, or weights of the folder."""
    try:
        from huggingface_hub import constants

        snapshots = Path(constants.HF_HUB_CACHE) / f"models--{slot.repo.replace('/', '--')}" / "snapshots"
        if not snapshots.is_dir():
            return False
        for snapshot in snapshots.iterdir():
            if (snapshot / slot.key).is_file() if _is_file(slot) else any((snapshot / slot.key).glob("*.safetensors")):
                return True
    except Exception:
        pass
    return False


def _fetch(slot: Slot) -> None:
    if _is_file(slot):
        downloads.fetch_file(slot.repo, slot.key)
    else:
        downloads.fetch_folder(slot.repo, [f"{slot.key}/*"])


def _run(slot: Slot, job: dict[str, Any]) -> None:
    def progress(_repo: str, sent: int, total: int) -> None:
        job.update(sent=sent, total=total)

    download_watch.listen(progress)
    try:
        _fetch(slot)
        job.update(status="done", sent=job["total"] or job["sent"])
    except Exception as exc:  # shown in Settings: a gated repository, no space, no network
        job.update(status="error", error=str(exc)[:600])
    finally:
        job["finished"] = time.time()


def start(slot: Slot) -> bool:
    """Start the download in the background; False when this file is already being downloaded."""
    key = (slot.repo, slot.key)
    with _LOCK:
        if _JOBS.get(key, {}).get("status") == "running":
            return False
        job = {"status": "running", "sent": 0, "total": 0, "error": None, "started": time.time(), "finished": None}
        _JOBS[key] = job
    threading.Thread(target=_run, args=(slot, job), daemon=True, name=f"model-file-{slot.repo}").start()
    return True


def job_of(repo: str, key: str) -> dict[str, Any] | None:
    job = _JOBS.get((repo, key))
    return {k: job[k] for k in ("status", "sent", "total", "error")} if job else None
