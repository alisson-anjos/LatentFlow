"""Read-only browsing of any folder of the machine: what opens, what is refused, and that nothing can be written."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest
from fastapi.testclient import TestClient

from latentflow import main
from latentflow.core import computer_browse
from latentflow.core import model_locations as registry
from latentflow.core.database import init_db

P = PurePosixPath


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


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    folder = tmp_path / "elsewhere" / "my_dataset"
    (folder / "faces").mkdir(parents=True)
    (folder / "001.png").write_bytes(b"png")
    (folder / "001.txt").write_text("a caption", encoding="utf-8")
    (folder / ".hidden").mkdir()
    return folder


def _rule(path: str) -> str | None:
    return computer_browse.refusal(
        P(path), home=P("/home/me"), system=[P(item) for item in registry._POSIX_SYSTEM],
        dot_allowed=[P("/home/me/.cache/huggingface")], workspace=P("/srv/lf/workspace"), repo=P("/srv/lf"),
        exempt=[P(item) for item in registry._POSIX_EXEMPT])


def test_rules() -> None:
    for allowed in ("/", "/home", "/home/me", "/data/sets", "/mnt/d/datasets", "/run/media/me/disk",
                    "/home/me/.cache/huggingface/hub", "/srv/lf/workspace/datasets"):
        assert _rule(allowed) is None, allowed
    for refused in ("/etc", "/proc/1", "/usr/share", "/var/lib", "/lib64", "/home/me/.ssh", "/data/.git/x",
                    "/srv/lf", "/srv/lf/backend"):
        assert _rule(refused), refused


def test_opens_a_folder_outside_the_workspace(client: TestClient, dataset: Path) -> None:
    body = client.get("/api/fs/browse", params={"path": str(dataset)}).json()
    assert body["read_only"] and body["location_id"] == "computer"
    assert body["current_rel"] == str(dataset) and body["parent_rel"] == str(dataset.parent)
    assert [d["name"] for d in body["dirs"]] == ["faces"]  # hidden folders are left out
    assert [f["name"] for f in body["files"]] == ["001.png", "001.txt"]
    assert body["dirs"][0]["workspace_path"] == str(dataset / "faces")  # absolute: nodes read it where it is
    labels = [s["label"] for s in body["shortcuts"]]
    assert "Home" in labels or "Computer" in labels

    # a file, or a path not written yet, opens the folder above it
    assert client.get("/api/fs/browse", params={"path": str(dataset / "001.png")}).json()["current_rel"] == str(dataset)
    assert client.get("/api/fs/browse", params={"path": str(dataset / "new" / "x.txt")}).json()["current_rel"] == str(dataset)

    preview = client.get("/api/fs/preview", params={"path": str(dataset / "001.txt")}).json()
    assert preview["content"] == "a caption"

    # other files are listed by name but cannot be opened (keys, configs)
    (dataset / "credentials.json").write_text('{"api_key": "secret"}', encoding="utf-8")
    assert client.get("/api/fs/preview", params={"path": str(dataset / "credentials.json")}).status_code == 404
    assert client.get("/api/dataset/artifact", params={"path": str(dataset / "credentials.json")}).status_code == 404
    assert client.get("/api/dataset/artifact", params={"path": str(dataset / "001.txt")}).status_code == 200


def test_refused_and_disabled_paths_fall_back_to_the_workspace(client: TestClient, dataset: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    body = client.get("/api/fs/browse", params={"path": "/etc"}).json()
    assert not body.get("read_only") and body["current_rel"] == "" and "system folder" in body["notice"]
    assert client.get("/api/fs/preview", params={"path": "/etc/hostname"}).status_code in (403, 404)
    hidden = client.get("/api/fs/browse", params={"path": str(dataset / ".hidden")}).json()
    assert hidden["current_rel"] == "" and "Hidden" in hidden["notice"]

    monkeypatch.setenv(computer_browse.ENV, "false")
    body = client.get("/api/fs/browse", params={"path": str(dataset)}).json()
    assert body["current_rel"] == "" and computer_browse.ENV in body["notice"]
    assert not any(s.get("location_id", "").startswith("computer") for s in body["shortcuts"])

    monkeypatch.delenv(computer_browse.ENV)
    monkeypatch.setenv(registry.ENV_LOCKED, "true")  # an operator-locked server keeps it off unless asked for
    assert not computer_browse.enabled()


def test_nothing_outside_the_workspace_can_be_written(client: TestClient, dataset: Path) -> None:
    """Writing endpoints keep their old rule: every path lands inside the workspace, so a browsed folder is never
    changed."""
    client.post("/api/fs/mkdir", json={"parent_path": str(dataset), "folder_name": "x"})
    client.post("/api/fs/write", json={"path": str(dataset / "001.txt"), "content": "changed"})
    client.delete("/api/fs/delete", params={"path": str(dataset / "001.png")})
    assert not (dataset / "x").exists()
    assert (dataset / "001.txt").read_text(encoding="utf-8") == "a caption" and (dataset / "001.png").exists()


def test_workspace_paths_keep_the_workspace_browser(client: TestClient) -> None:
    (main.WORKSPACE_DIR / "datasets" / "mine").mkdir(parents=True)
    body = client.get("/api/fs/browse", params={"path": str(main.WORKSPACE_DIR / "datasets" / "mine")}).json()
    assert not body.get("read_only") and body["current_rel"] == "datasets/mine" and "notice" not in body


def test_climbing_out_of_the_workspace_by_dots_is_still_refused(client: TestClient) -> None:
    """A relative path with ".." must not reach the rest of the machine through the workspace browser."""
    for path in ("../../etc", "../..", "./workspace/../../", "datasets/../../.."):
        assert client.get("/api/fs/browse", params={"path": path}).status_code == 403, path


def test_model_files_outside_the_workspace_can_be_inspected(client: TestClient, dataset: Path) -> None:
    import torch
    from safetensors.torch import save_file

    weights = dataset.parent / "models" / "vae.safetensors"
    weights.parent.mkdir()
    save_file({"decoder.conv.weight": torch.zeros(4, 4, 3, 3)}, str(weights))
    body = client.get("/api/model-files/inspect", params={"path": str(weights)})
    assert body.status_code == 200 and "decoder.conv.weight" in body.text
    hidden = dataset / ".hidden" / "x.safetensors"
    save_file({"w": torch.zeros(1)}, str(hidden))
    assert client.get("/api/model-files/inspect", params={"path": str(hidden)}).status_code == 404
    assert client.get("/api/model-files/inspect", params={"path": str(dataset / "001.txt")}).status_code == 404
