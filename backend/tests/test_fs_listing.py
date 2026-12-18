"""Paged folder listings: pages, totals, counts, search, order, and the old listing for callers that do not page."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from latentflow import main
from latentflow.core import computer_browse
from latentflow.core import model_locations as registry
from latentflow.core.database import init_db


@pytest.fixture(autouse=True)
def _clean_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (registry.ENV_PATHS, registry.ENV_LOCKED, computer_browse.ENV):
        monkeypatch.delenv(key, raising=False)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(main, "WORKSPACE_DIR", workspace)
    monkeypatch.setattr(registry, "WORKSPACE_DIR", workspace)
    init_db()


@pytest.fixture
def client() -> TestClient:
    return TestClient(main.app)


def _fill(folder: Path, pictures: int, folders: int = 0) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(pictures):
        (folder / f"{i:04d}.png").write_bytes(b"x" * (i + 1))
        (folder / f"{i:04d}.txt").write_text("caption", encoding="utf-8")
    for i in range(folders):
        (folder / f"ref_{i:03d}").mkdir()
    (folder / ".hidden").write_text("no", encoding="utf-8")
    return folder


@pytest.mark.parametrize("where", ["workspace", "computer"])
def test_pages_cover_the_whole_folder(client: TestClient, tmp_path: Path, where: str) -> None:
    folder = _fill(main.WORKSPACE_DIR / "datasets" / "big" if where == "workspace" else tmp_path / "out" / "big", 400, 3)
    path = "datasets/big" if where == "workspace" else str(folder)

    first = client.get("/api/fs/browse", params={"path": path, "limit": 250}).json()
    assert first["total_dirs"] == 3 and first["total_files"] == 800
    assert first["counts"] == {"dirs": 3, "files": 800, "images": 400, "videos": 0, "audio": 0, "captions": 400}
    assert [d["name"] for d in first["dirs"]] == ["ref_000", "ref_001", "ref_002"]  # folders come first
    assert len(first["files"]) == 247 and first["next_offset"] == 250

    seen = [f["name"] for f in first["files"]]
    offset = first["next_offset"]
    while offset is not None:
        page = client.get("/api/fs/browse", params={"path": path, "limit": 250, "offset": offset}).json()
        assert page["dirs"] == [] and page["current_rel"] == first["current_rel"]
        seen += [f["name"] for f in page["files"]]
        offset = page["next_offset"]
    assert seen == sorted(seen) and len(seen) == len(set(seen)) == 800 and ".hidden" not in seen

    found = client.get("/api/fs/browse", params={"path": path, "limit": 50, "q": "0399"}).json()
    assert [f["name"] for f in found["files"]] == ["0399.png", "0399.txt"] and found["total_files"] == 2
    assert found["counts"]["files"] == 800  # counts stay those of the whole folder

    biggest = client.get("/api/fs/browse", params={"path": path, "limit": 1, "sort": "size", "order": "desc",
                                                   "only": "files"}).json()
    assert biggest["files"][0]["name"] == "0399.png" and biggest["dirs"] == []
    only_dirs = client.get("/api/fs/browse", params={"path": path, "limit": 5000, "only": "dirs"}).json()
    assert len(only_dirs["dirs"]) == 3 and only_dirs["files"] == [] and only_dirs["next_offset"] is None
    counted = client.get("/api/fs/browse", params={"path": path, "limit": 0}).json()
    assert counted["dirs"] == counted["files"] == [] and counted["counts"]["images"] == 400


def test_callers_that_do_not_page_get_the_old_listing(client: TestClient) -> None:
    _fill(main.WORKSPACE_DIR / "datasets" / "big", 200, 250)
    body = client.get("/api/fs/browse", params={"path": "datasets/big"}).json()
    assert len(body["dirs"]) == 200 and len(body["files"]) == 300 and body["next_offset"] is None
    assert body["total_dirs"] == 250 and body["total_files"] == 400  # what was cut is now told
    assert body["files"][0] == {"name": "0000.png", "rel_path": "datasets/big/0000.png",
                                "workspace_path": "./workspace/datasets/big/0000.png", "size_mb": 0.0,
                                "modified_at": body["files"][0]["modified_at"]}


def test_links_are_still_checked(client: TestClient, tmp_path: Path) -> None:
    outside = _fill(tmp_path / "outside", 1)
    (main.WORKSPACE_DIR / "datasets").mkdir()
    (main.WORKSPACE_DIR / "datasets" / "escape").symlink_to(outside)
    body = client.get("/api/fs/browse", params={"path": "datasets", "limit": 100}).json()
    assert "escape" not in [d["name"] for d in body["dirs"]]  # a link out of the workspace is not listed, as before


@pytest.mark.skipif(sys.platform != "linux", reason="the root of a Linux machine")
def test_system_folders_stay_out_of_the_root_listing(client: TestClient) -> None:
    body = client.get("/api/fs/browse", params={"path": "/", "limit": 500}).json()
    names = {d["name"] for d in body["dirs"]}
    assert body.get("read_only") and not names & {"etc", "proc", "sys", "usr", "var", "dev", "boot", "root"}
    if os.path.isdir("/home"):
        assert "home" in names
