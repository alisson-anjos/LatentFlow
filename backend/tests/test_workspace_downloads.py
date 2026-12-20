import asyncio
from pathlib import Path
import http.server
import threading
import zipfile
from functools import partial

from latentflow.api import workspace_downloads as downloads


def _serve(folder):
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(folder))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_a_zip_by_url_is_downloaded_and_unpacked(tmp_path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    with zipfile.ZipFile(site / "set.zip", "w") as zf:
        zf.writestr("a.png", b"x" * 1000)
        zf.writestr("a.txt", "caption")
    server = _serve(site)
    workspace = tmp_path / "workspace"
    target = workspace / "datasets"
    request = downloads.DownloadRequest(url=f"http://127.0.0.1:{server.server_port}/set.zip", target_dir="datasets")
    job = downloads._job("file", request.url, target)
    try:
        asyncio.run(downloads._run(job, request, target, workspace.resolve()))
    finally:
        server.shutdown()
    assert job["status"] == "done", job["error"]
    assert job["sent"] == (site / "set.zip").stat().st_size and job["files"] == 2
    assert (target / "set" / "a.png").is_file() and (target / "set.zip").is_file()


def test_a_bad_address_is_reported_not_raised(tmp_path) -> None:
    request = downloads.DownloadRequest(url="http://127.0.0.1:9/nothing.zip")
    job = downloads._job("file", request.url, tmp_path)
    asyncio.run(downloads._run(job, request, tmp_path, tmp_path))
    assert job["status"] == "error" and job["error"]


def test_hugging_face_repositories_are_recognised() -> None:
    assert downloads._HF.match("hf:user/data-set")[2] == "user/data-set"
    assert downloads._HF.match("https://huggingface.co/datasets/user/name")[1] == "datasets"
    assert not downloads._HF.match("https://example.com/file.zip")


def test_private_repositories_use_the_integration_token(tmp_path, monkeypatch) -> None:
    import asyncio

    import huggingface_hub

    from latentflow.api import workspace_downloads as wd

    seen = {}

    class Api:
        def __init__(self, token=None):
            seen["api"] = token

        def repo_info(self, repo, repo_type, files_metadata):
            return type("Info", (), {"siblings": []})()

    def snapshot(repo, repo_type, local_dir, token=None):
        seen["snapshot"] = token
        Path(local_dir).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr("latentflow.core.hf_auth.hf_token", lambda: "hf_secret")
    job = wd._job("repo", "hf:datasets/me/private", tmp_path)
    asyncio.run(wd._fetch_repo(job, "datasets", "me/private", tmp_path))
    assert seen == {"api": "hf_secret", "snapshot": "hf_secret"} and job["status"] == "done"
