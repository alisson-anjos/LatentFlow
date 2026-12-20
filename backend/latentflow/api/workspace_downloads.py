"""Downloads the server makes itself into the workspace: a file by URL, or a Hugging Face dataset or model repository.

The server does the work, so it goes on when the page reloads or the browser closes. A zip can be unpacked when done.
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()

_JOBS: dict[str, dict[str, Any]] = {}
_HF = re.compile(r"^(?:hf:|https://huggingface\.co/)(?:(datasets|models)/)?([\w.-]+/[\w.-]+)/?$")
CHUNK = 1 << 20


class DownloadRequest(BaseModel):
    url: str
    #: workspace folder that receives the file or repository
    target_dir: str = "datasets"
    extract: bool = True


def _job(kind: str, url: str, target: Path) -> dict[str, Any]:
    job = {"id": uuid.uuid4().hex[:10], "kind": kind, "url": url, "name": "", "target": str(target), "sent": 0, "total": 0,
           "stage": "download", "status": "running", "error": None, "started": time.time(), "result": None}
    _JOBS[job["id"]] = job
    return job


def _file_name(url: str, response: httpx.Response) -> str:
    disposition = response.headers.get("content-disposition", "")
    named = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', disposition)
    name = unquote(named[1]) if named else Path(urlparse(str(response.url)).path).name
    return re.sub(r"[^\w.-]+", "_", name) or "download"


async def _fetch_file(job: dict[str, Any], url: str, folder: Path, extract: bool, workspace: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(60.0, connect=20.0)) as client:
        async with client.stream("GET", url) as response:
            if response.status_code >= 400:
                raise RuntimeError(f"The address answered HTTP {response.status_code}.")
            job["name"] = _file_name(url, response)
            job["total"] = int(response.headers.get("content-length") or 0)
            destination = folder / job["name"]
            partial = destination.with_name(destination.name + ".part")
            with partial.open("wb") as out:
                async for chunk in response.aiter_bytes(CHUNK):
                    out.write(chunk)
                    job["sent"] += len(chunk)
            partial.replace(destination)
    job["result"] = str(destination)
    if extract and destination.suffix.lower() == ".zip":
        from latentflow.api.workspace_archives import extract_into_sibling

        job["stage"] = "extract"
        unpacked, count = await asyncio.to_thread(extract_into_sibling, destination, workspace)
        job["result"], job["files"] = str(unpacked), count


async def _fetch_repo(job: dict[str, Any], kind: str, repo: str, folder: Path) -> None:
    from huggingface_hub import HfApi, snapshot_download

    from latentflow.core.hf_auth import hf_token

    token = hf_token()  # the Hugging Face integration's token: private and gated repositories
    repo_type = "dataset" if kind != "models" else "model"
    job["name"] = repo
    info = await asyncio.to_thread(HfApi(token=token).repo_info, repo, repo_type=repo_type, files_metadata=True)
    job["total"] = sum(getattr(s, "size", 0) or 0 for s in info.siblings or [])
    target = folder / repo.split("/")[-1]

    def progress() -> None:  # the bytes already on disk are the progress
        while job["status"] == "running":
            job["sent"] = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) if target.exists() else 0
            time.sleep(1)

    watcher = asyncio.get_running_loop().run_in_executor(None, progress)
    await asyncio.to_thread(snapshot_download, repo, repo_type=repo_type, local_dir=target, token=token)
    job["result"] = str(target)
    job["sent"] = max(job["total"], await asyncio.to_thread(  # a repository of many files: off the event loop
        lambda: sum(f.stat().st_size for f in target.rglob("*") if f.is_file())))
    job["status"] = "done"
    await watcher


async def _run(job: dict[str, Any], request: DownloadRequest, folder: Path, workspace: Path) -> None:
    try:
        repo = _HF.match(request.url.strip())
        if repo:
            await _fetch_repo(job, repo[1] or "datasets", repo[2], folder)
        else:
            await _fetch_file(job, request.url.strip(), folder, request.extract, workspace)
        job["status"] = "done"
    except Exception as exc:  # reported to the person through the job
        job["status"], job["error"] = "error", str(exc)[:400]


@router.post("/api/fs/download-url")
async def start_download(request: DownloadRequest) -> dict[str, Any]:
    from latentflow.main import WORKSPACE_DIR, _resolve_workspace_subpath

    url = request.url.strip()
    if not (_HF.match(url) or urlparse(url).scheme in ("http", "https")):
        raise HTTPException(status_code=400, detail="Give an http(s) address, or a Hugging Face repository as hf:user/name.")
    folder = _resolve_workspace_subpath(request.target_dir)
    job = _job("repo" if _HF.match(url) else "file", url, folder)
    asyncio.create_task(_run(job, request, folder, WORKSPACE_DIR.resolve()))
    return job


@router.get("/api/fs/downloads")
def list_downloads() -> list[dict[str, Any]]:
    """Downloads of this server session: running ones first, then the last finished."""
    jobs = sorted(_JOBS.values(), key=lambda j: (j["status"] != "running", -j["started"]))
    return jobs[:20]
