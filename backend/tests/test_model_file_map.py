"""The Settings view of workspace/local_files.json and the matches found in the model locations."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from latentflow import main
from latentflow.core import model_file_fetch as file_fetch
from latentflow.core import model_file_map as file_map
from latentflow.core import model_locations as registry
from latentflow.core.database import init_db
from latentflow.models.common.local_files import mapping_for

QWEN = "Qwen/Qwen-Image-2.1"
URL = "/api/model-locations/files"


@pytest.fixture(autouse=True)
def _clean_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (registry.ENV_PATHS, registry.ENV_LOCKED, "HF_HOME", "HF_HUB_CACHE"):
        monkeypatch.delenv(key, raising=False)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(main, "WORKSPACE_DIR", workspace)
    monkeypatch.setattr(registry, "WORKSPACE_DIR", workspace)
    monkeypatch.setenv("LATENTFLOW_LOCAL_FILES", str(workspace / "local_files.json"))
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))  # never the real cache
    monkeypatch.setattr(file_fetch, "_JOBS", {})
    init_db()


@pytest.fixture
def client() -> TestClient:
    return TestClient(main.app)


@pytest.fixture
def comfy(tmp_path: Path) -> Path:
    root = tmp_path / "ComfyUI" / "models"
    for name in ("diffusion_models/qwen_image_2.1_bf16.safetensors", "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
                 "diffusion_models/sub/flux-2-klein-9b.safetensors", "vae/qwen_image_2.1_vae_bf16.safetensors",
                 "vae/flux2-vae.safetensors", "loras/qwen_image_2.1_style.safetensors", "vae/notes.txt"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"x")
    assert registry.save_user_locations([{"name": "comfy", "path": str(root), "kind": "comfyui", "enabled": True}]) == []
    return root


def _slot(body: dict, repo: str, key: str) -> dict:
    return next(row for row in body["slots"] if (row["repo"], row["key"]) == (repo, key))


def test_slots_name_files_the_families_really_ask_for() -> None:
    """A slot whose repository or file no longer appears in the model code is stale."""
    package = Path(file_map.__file__).resolve().parents[1]
    sources = [f.read_text(encoding="utf-8") for folder in ("models", "training/backends") for f in (package / folder).rglob("*.py")]
    for slot in file_map.SLOTS:
        key = slot.key if slot.key.endswith(".safetensors") else f'"{slot.key}/'
        spellings = {key, key.replace("_ref2va_", "_{self.mode}_"), key.replace("_fl2va_", "_{self.mode}_")}  # built per mode
        assert any(slot.repo in text for text in sources), slot
        assert any(spelling in text for text in sources for spelling in spellings), slot
    assert len({(slot.repo, slot.key) for slot in file_map.SLOTS}) == len(file_map.SLOTS)


def test_overview_without_a_map_or_locations(client: TestClient) -> None:
    body = client.get(URL, params={"scan": True}).json()
    assert body["error"] is None and body["other"] == [] and body["locked"] is False
    assert len(body["slots"]) == len(file_map.SLOTS)
    assert all(row["path"] == "" and not row["exists"] and row["candidates"] == [] for row in body["slots"])
    assert not Path(body["file"]).exists()


def test_scan_ranks_matches_and_auto_map_keeps_existing_entries(comfy: Path, client: TestClient) -> None:
    assert _slot(client.get(URL).json(), QWEN, "transformer")["candidates"] == []  # no walk unless asked
    body = client.get(URL, params={"scan": True}).json()
    transformer = _slot(body, QWEN, "transformer")["candidates"]
    assert [c["name"] for c in transformer] == ["qwen_image_2.1_int8_convrot.safetensors", "qwen_image_2.1_bf16.safetensors"]
    assert transformer[0]["location"] == "comfy" and transformer[0]["path"] == str(comfy / "diffusion_models" / transformer[0]["name"])
    assert _slot(body, "black-forest-labs/FLUX.2-klein-base-9B", "flux-2-klein-base-9b.safetensors")["candidates"][0]["path"] \
        == str(comfy / "diffusion_models" / "sub" / "flux-2-klein-9b.safetensors")
    assert _slot(body, QWEN, "text_encoder")["candidates"] == []

    chosen = str(comfy / "diffusion_models" / "qwen_image_2.1_bf16.safetensors")
    Path(body["file"]).write_text(json.dumps({QWEN: {"transformer": chosen, "vae": "/gone.safetensors"}, "me/mine": {"": chosen}}))
    done = client.post(f"{URL}/auto").json()
    assert {(a["repo"], a["key"]) for a in done["added"]} == {
        (QWEN, "vae"), ("black-forest-labs/FLUX.2-klein-base-9B", "flux-2-klein-base-9b.safetensors"),
        ("Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors")}
    assert _slot(done, QWEN, "transformer")["path"] == chosen  # kept
    assert _slot(done, QWEN, "vae") | {"candidates": []} == {
        "family": "Qwen-Image 2.1", "part": "VAE", "repo": QWEN, "key": "vae", "exists": True, "candidates": [],
        "cached": False, "download": None, "path": str(comfy / "vae" / "qwen_image_2.1_vae_bf16.safetensors")}
    assert done["other"] == [{"repo": "me/mine", "key": "", "path": chosen, "exists": True}]
    assert client.post(f"{URL}/auto").json()["added"] == []
    assert mapping_for(QWEN)["vae"] == comfy / "vae" / "qwen_image_2.1_vae_bf16.safetensors"  # what loading reads


def test_a_link_out_of_the_location_is_not_suggested(comfy: Path, tmp_path: Path, client: TestClient) -> None:
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"x")
    (comfy / "text_encoders").mkdir()
    (comfy / "text_encoders" / "qwen3vl_8b_int8_convrot.safetensors").symlink_to(outside)
    assert _slot(client.get(URL, params={"scan": True}).json(), QWEN, "text_encoder")["candidates"] == []


def test_set_and_forget_an_entry(comfy: Path, tmp_path: Path, client: TestClient) -> None:
    file = comfy / "vae" / "flux2-vae.safetensors"
    (main.WORKSPACE_DIR / "models").mkdir()
    (main.WORKSPACE_DIR / "models" / "mine.safetensors").write_bytes(b"x")
    (tmp_path / "elsewhere.safetensors").write_bytes(b"x")

    def put(path: str | None, repo: str = QWEN, key: str = "vae"):
        return client.put(URL, json={"repo": repo, "key": key, "path": path})

    assert _slot(put(str(file)).json(), QWEN, "vae")["path"] == str(file)
    assert _slot(put("./workspace/models/mine.safetensors").json(), QWEN, "vae")["path"] \
        == str(main.WORKSPACE_DIR / "models" / "mine.safetensors")
    for bad in (str(tmp_path / "elsewhere.safetensors"), "/etc/hostname", str(comfy / "vae"), str(comfy / "nope.safetensors"), "",
                "../elsewhere.safetensors"):
        assert put(bad).status_code == 400, bad
    for repo, key in (("no-owner", "vae"), ("a/b/c", "vae"), (QWEN, "../vae"), (QWEN, "a\\b")):
        assert put(str(file), repo, key).status_code == 400, (repo, key)
    assert put(str(file), "me/mine", "/sub/model.safetensors").json()["other"] == [
        {"repo": "me/mine", "key": "sub/model.safetensors", "path": str(file), "exists": True}]
    body = put(None).json()
    assert _slot(body, QWEN, "vae")["path"] == "" and json.loads(Path(body["file"]).read_text()) == {
        "me/mine": {"sub/model.safetensors": str(file)}}
    assert put(None, "me/mine", "sub/model.safetensors").json()["other"] == []
    assert json.loads(Path(body["file"]).read_text()) == {}


def test_a_broken_map_is_reported_and_never_overwritten(comfy: Path, client: TestClient) -> None:
    target = main.WORKSPACE_DIR / "local_files.json"
    target.write_text("{ not json")
    assert "cannot be read" in client.get(URL).json()["error"]
    assert client.put(URL, json={"repo": QWEN, "key": "vae", "path": str(comfy / "vae" / "flux2-vae.safetensors")}).status_code == 400
    assert client.post(f"{URL}/auto").status_code == 400
    assert target.read_text() == "{ not json"


def test_locked_server_refuses_changes(comfy: Path, monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    monkeypatch.setenv(registry.ENV_LOCKED, "true")
    assert client.put(URL, json={"repo": QWEN, "key": "vae", "path": None}).status_code == 403
    assert client.post(f"{URL}/auto").status_code == 403
    assert client.get(URL).json()["locked"] is True


def _wait(client: TestClient, repo: str, key: str) -> dict:
    for _ in range(200):
        row = _slot(client.get(URL).json(), repo, key)
        if row["download"] and row["download"]["status"] != "running":
            return row
        time.sleep(0.02)
    raise AssertionError("the download did not finish")


def test_download_a_known_file_into_the_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    asked: list[tuple] = []
    release = threading.Event()

    def fetch_file(repo: str, name: str) -> Path:
        asked.append((repo, name))
        release.wait(5)
        target = tmp_path / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / "abc" / name
        target.parent.mkdir(parents=True)
        target.write_bytes(b"x")
        return target

    def fetch_folder(repo: str, patterns: list[str]) -> Path:
        asked.append((repo, tuple(patterns)))
        raise RuntimeError(f"{repo} is restricted. Accept its license.")

    monkeypatch.setattr(file_fetch.downloads, "fetch_file", fetch_file)
    monkeypatch.setattr(file_fetch.downloads, "fetch_folder", fetch_folder)
    flux = ("Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors")
    body = {"repo": flux[0], "key": flux[1]}
    assert _slot(client.get(URL).json(), *flux) | {"candidates": []} == {
        "family": "FLUX.2 Klein", "part": "VAE", "repo": flux[0], "key": flux[1], "path": "", "exists": False,
        "candidates": [], "cached": False, "download": None}
    started = client.post(f"{URL}/download", json=body)
    assert started.status_code == 200 and _slot(started.json(), *flux)["download"]["status"] == "running"
    assert client.post(f"{URL}/download", json=body).status_code == 409
    release.set()
    row = _wait(client, *flux)
    assert row["download"] == {"status": "done", "sent": 0, "total": 0, "error": None} and row["cached"] is True
    assert row["path"] == ""  # nothing is mapped: the model finds the file in the cache

    assert client.post(f"{URL}/download", json={"repo": QWEN, "key": "transformer"}).status_code == 200
    failed = _wait(client, QWEN, "transformer")
    assert failed["download"]["status"] == "error" and "restricted" in failed["download"]["error"] and not failed["cached"]
    assert asked == [flux, (QWEN, ("transformer/*",))]
    assert client.post(f"{URL}/download", json={"repo": "me/mine", "key": "x.safetensors"}).status_code == 400


def test_cached_folder_weights_are_seen(tmp_path: Path, client: TestClient) -> None:
    folder = tmp_path / "hub" / "models--Qwen--Qwen-Image-2.1" / "snapshots" / "abc" / "vae"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    assert _slot(client.get(URL).json(), QWEN, "vae")["cached"] is False
    (folder / "model.safetensors").write_bytes(b"x")
    assert _slot(client.get(URL).json(), QWEN, "vae")["cached"] is True
