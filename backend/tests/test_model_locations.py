"""Model locations: registry rules, containment, read-only browsing, and the workspace behaviour left unchanged."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from latentflow import main
from latentflow.core import computer_browse
from latentflow.core import model_locations as registry
from latentflow.core.database import init_db

P, W = PurePosixPath, PureWindowsPath


@pytest.fixture(autouse=True)
def _clean_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (registry.ENV_PATHS, registry.ENV_LOCKED, "HF_HOME", "HF_HUB_CACHE"):
        monkeypatch.delenv(key, raising=False)
    # these tests cover model locations alone; browsing the rest of the machine is in test_computer_browse.py
    monkeypatch.setenv(computer_browse.ENV, "false")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(main, "WORKSPACE_DIR", workspace)
    monkeypatch.setattr(registry, "WORKSPACE_DIR", workspace)
    init_db()


@pytest.fixture
def client() -> TestClient:
    return TestClient(main.app)


def _folder(tmp_path: Path, name: str) -> Path:
    folder = tmp_path / name
    folder.mkdir(parents=True)
    return folder


def _add(*folders: Path, enabled: bool = True) -> None:
    assert registry.save_user_locations([{"name": f.name, "path": str(f), "kind": "folder", "enabled": enabled}
                                         for f in folders]) == []


# ---- pure rules ----

def _posix(path: str, home: str = "/home/me", wsl: bool = False, fold: bool = False) -> str | None:
    system = [P(item) for item in registry._POSIX_SYSTEM] + ([P("/mnt/c/Windows")] if wsl else [])
    return registry.refusal(
        P(path), home=P(home), system=system,
        dot_allowed=[P(home) / ".cache" / "huggingface"], workspace=P("/srv/lf/workspace"),
        protected=[P("/srv/lf/workspace"), P("/data/lf.db"), P("/srv/lf")], repo=P("/srv/lf"),
        exempt=[P(item) for item in registry._POSIX_EXEMPT], drive_parents=[P("/mnt")] if wsl else [], fold=fold)


def test_posix_refusals() -> None:
    assert _posix("/") and _posix("/home/me")
    for system in ("/etc", "/etc/ssl", "/proc/1", "/sys", "/dev", "/boot", "/root/x", "/var/lib/x", "/usr/share",
                   "/bin", "/sbin", "/lib", "/lib64/x", "/libx32"):
        assert "system folder" in _posix(system), system
    assert "Hidden" in _posix("/home/me/.ssh") and "Hidden" in _posix("/home/me/.config/x")
    assert "inside the workspace" in _posix("/srv/lf/workspace/models")
    assert "contains LatentFlow" in _posix("/srv") and "contains LatentFlow" in _posix("/data")
    assert _posix("/home/me/.cache/huggingface/hub") is None
    assert _posix("/home/me/ComfyUI/models") is None and _posix("/mnt/models") is None
    assert _posix("/opt/lib/models") is None
    assert "inside LatentFlow" in _posix("/srv/lf/backend") and "inside LatentFlow" in _posix("/srv/lf/.git")
    assert "holds your home" in _posix("/home")  # every user's home, ~/.ssh included
    assert _posix("/run/media/me/USB/models") is None  # removable drives on Fedora, Arch, openSUSE
    assert "system folder" in _posix("/run/media") and "system folder" in _posix("/run/user/1000")
    # WSL: /mnt/<letter> is a whole Windows drive
    assert "too broad" in _posix("/mnt/c", wsl=True) and "system folder" in _posix("/mnt/c/Windows", wsl=True)
    assert "holds the system folder" in _posix("/mnt", wsl=True) and _posix("/mnt/d/models", wsl=True) is None
    assert _posix("/mnt/c") is None  # not WSL: an ordinary mount point
    # macOS ignores case: another spelling of home must not get past the rules
    assert "home folder" in _posix("/HOME/ME", fold=True) and "Hidden" in _posix("/Home/me/.SSH", fold=True)
    assert "contains LatentFlow" in _posix("/SRV", fold=True) and _posix("/home/ME/ComfyUI/models", fold=True) is None
    # A pod running as root: its home is /root, so folders in it are allowed, /root itself and its dot folders are not.
    assert _posix("/root/ComfyUI/models", home="/root") is None
    assert _posix("/root/.cache/huggingface/hub", home="/root") is None
    assert _posix("/root", home="/root") and _posix("/root/.ssh", home="/root") and _posix("/etc", home="/root")


def _windows(path: str) -> str | None:
    home = W(r"C:\Users\me")
    return registry.refusal(
        W(path), home=home,
        system=[W(r"C:\Windows"), W(r"C:\Program Files*"), home / "AppData" / "Roaming", home / "AppData" / "Local"],
        dot_allowed=[home / ".cache" / "huggingface"], workspace=W(r"D:\LatentFlow\workspace"),
        protected=[W(r"D:\LatentFlow\workspace"), W(r"D:\LatentFlow\workspace\latentflow.db"), W(r"D:\LatentFlow")],
        repo=W(r"D:\LatentFlow"))


def test_windows_refusals_on_pure_paths() -> None:
    for root in ("C:\\", "D:/", r"\\server\share"):
        assert "too broad" in _windows(root), root
    assert "home folder" in _windows(r"c:\users\ME")
    for system in (r"C:\Windows\System32", r"c:\windows", r"C:\Program Files\x", r"C:\Program Files (x86)\y",
                   r"C:\Users\me\AppData\Roaming\x", r"C:\Users\me\AppData\Local\ComfyUI"):
        assert "system folder" in _windows(system), system
    assert "Hidden" in _windows(r"C:\Users\me\.ssh")
    assert "inside the workspace" in _windows(r"D:\LatentFlow\workspace\models")
    assert "contains LatentFlow" in _windows("D:\\LatentFlow")
    assert "inside LatentFlow" in _windows(r"D:\LatentFlow\other")
    assert "holds your home" in _windows(r"C:\Users") and "holds the system folder" in _windows(r"C:\Users\me\AppData")
    # extended-length prefixes are read as the plain path
    assert "system folder" in _windows(r"\\?\C:\Windows") and "system folder" in _windows(r"\\.\C:\Windows")
    assert "home folder" in _windows(r"\\?\C:\Users\me") and "Hidden" in _windows(r"\\?\C:\Users\me\.ssh")
    assert "contains LatentFlow" in _windows(r"\\?\D:\LatentFlow") and "too broad" in _windows(r"\\?\UNC\server\share")
    for ok in (r"C:\Users\me\Documents\ComfyUI\models", r"E:\SwarmUI\Models", r"\\server\share\models",
               r"C:\Users\me\.cache\huggingface\hub", r"\\?\E:\models", r"\\?\UNC\server\share\models"):
        assert _windows(ok) is None, ok


# ---- validation against this server ----

def test_validate_path(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "models")
    (folder / "a.txt").write_text("x")
    assert registry.validate_path(str(folder)) == (folder.resolve(), None)
    assert registry.validate_path("")[1] and registry.validate_path("models")[1] == "Use a full (absolute) path."
    assert registry.validate_path(str(tmp_path / "missing"))[1] == "Folder not found."
    assert registry.validate_path(str(folder / "a.txt"))[1] == "This is a file, not a folder."
    assert "too broad" in registry.validate_path("/")[1]
    assert "home folder" in registry.validate_path(str(Path.home()))[1]
    assert "system folder" in registry.validate_path("/etc")[1]
    assert "inside the workspace" in registry.validate_path(str(registry.WORKSPACE_DIR))[1]
    assert "contains LatentFlow" in registry.validate_path(str(tmp_path))[1]  # holds the workspace and the database
    assert "contains LatentFlow" in registry.validate_path(str(registry.REPO_ROOT))[1]
    link = tmp_path / "link_to_root"
    link.symlink_to("/")
    assert "too broad" in registry.validate_path(str(link))[1]  # judged by where it really points


def test_save_list_and_missing_folder(tmp_path: Path) -> None:
    one, two = _folder(tmp_path, "one"), _folder(tmp_path, "two")
    assert registry.list_locations() == []
    _add(one, two)
    listed = registry.list_locations()
    assert [(loc["path"], loc["source"], loc["locked"], loc["exists"], loc["error"]) for loc in listed] == [
        (str(one), "user", False, True, None), (str(two), "user", False, True, None)]
    assert listed[0]["id"] == registry.location_id(one) and listed[0]["id"] != listed[1]["id"]
    two.rmdir()  # a drive unplugged: listed as missing, never raises, and can still be saved again
    assert [loc["exists"] for loc in registry.list_locations()] == [True, False]
    assert registry.save_user_locations([{"path": str(one)}, {"path": str(two), "enabled": False}]) == []
    errors = registry.save_user_locations([{"path": str(one)}, {"path": str(one)}, {"path": str(tmp_path / "new")},
                                           {"path": str(one), "kind": "nope"}])
    assert [(e["index"], e["reason"].split(":")[0]) for e in errors] == [
        (1, "This folder is in the list twice."), (2, "Folder not found."), (3, "Unknown kind 'nope'")]
    assert len(registry.list_locations()) == 2  # nothing saved on error


def test_unreachable_or_refused_saved_location_does_not_block(tmp_path: Path) -> None:
    mount, other = _folder(tmp_path, "mnt") / "models", _folder(tmp_path, "other")
    mount.mkdir()
    _add(mount)
    os.chmod(mount.parent, 0)  # an offline share or a folder without access
    try:
        if os.access(mount, os.R_OK):
            pytest.skip("running as root: permissions are not enforced")
        assert registry.save_user_locations([{"path": str(mount)}, {"path": str(other)}]) == []
        assert [(loc["exists"], loc["error"]) for loc in registry.list_locations()] == [(False, None), (True, None)]
    finally:
        os.chmod(mount.parent, 0o755)
    # an entry saved before rules got stricter stays listed with its error, is never read, and does not block edits
    registry.db_set_config(registry.CONFIG_KEY, [{"path": "/etc", "name": "etc"}, {"path": str(other)}])
    assert "system folder" in registry.list_locations()[0]["error"]
    assert registry.resolve_readable("/etc/hostname") is None
    assert registry.save_user_locations([{"path": "/etc"}, {"path": str(other), "enabled": False}]) == []
    assert [loc["enabled"] for loc in registry.list_locations()] == [True, False]
    assert registry.save_user_locations([{"path": "/etc/ssl"}])[0]["reason"] == "/etc is a system folder."


def test_env_locations_and_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    user, env, gone = _folder(tmp_path, "user"), _folder(tmp_path, "env"), tmp_path / "gone"
    _add(user)
    monkeypatch.setenv(registry.ENV_PATHS, os.pathsep.join([str(env), str(gone), "/etc"]))
    listed = registry.list_locations()
    assert [(loc["path"], loc["source"], loc["locked"], loc["exists"]) for loc in listed] == [
        (str(env), "env", True, True), (str(gone), "env", True, False), ("/etc", "env", True, True),
        (str(user), "user", False, True)]
    assert "system folder" in listed[2]["error"]
    assert registry.save_user_locations([{"path": str(env)}, {"path": str(user)}]) == []  # env entry dropped
    assert [loc["source"] for loc in registry.list_locations()] == ["env", "env", "env", "user"]
    assert registry.resolve_readable("/etc/hostname") is None  # an invalid env entry is never readable

    monkeypatch.setenv(registry.ENV_LOCKED, "true")
    body = client.get("/api/model-locations").json()
    assert body["locked"] is True and [loc["source"] for loc in body["locations"]] == ["env", "env", "env"]
    assert client.put("/api/model-locations", json={"locations": []}).status_code == 403
    with pytest.raises(PermissionError):
        registry.save_user_locations([])


# ---- containment ----

def test_containment(tmp_path: Path) -> None:
    root, other, outside = _folder(tmp_path, "root"), _folder(tmp_path, "other"), _folder(tmp_path, "outside")
    (root / "sub").mkdir()
    (root / "sub" / "m.safetensors").write_bytes(b"x")
    (outside / "secret.txt").write_text("s")
    (other / "shared.safetensors").write_bytes(b"y")
    (root / "escape.txt").symlink_to(outside / "secret.txt")
    (root / "to_other.safetensors").symlink_to(other / "shared.safetensors")
    assert registry.resolve_readable(str(root / "sub" / "m.safetensors")) is None  # nothing configured
    _add(root, other)
    hit = registry.resolve_readable(str(root / "sub" / "m.safetensors"))
    assert hit and hit.root == root.resolve() and hit.location["path"] == str(root)
    assert registry.resolve_readable(str(root)).resolved == root.resolve()
    assert registry.resolve_readable(str(root / "sub" / ".." / ".." / "outside" / "secret.txt")) is None
    assert registry.resolve_readable(str(root / "escape.txt")) is None
    assert registry.resolve_readable(str(root / "to_other.safetensors")).root == other.resolve()  # between two roots
    assert registry.resolve_readable("sub/m.safetensors") is None and registry.resolve_readable("") is None
    assert registry.resolve_readable(str(root) + "/\x00bad") is None
    assert registry.resolve_readable(str(tmp_path / "root2" / "x")) is None  # a sibling sharing the prefix
    (root / ".cfg").mkdir()
    (root / ".cfg" / "hosts.yml").write_text("token")
    (root / "to_hidden").symlink_to(root / ".cfg")
    for hidden in (root / ".cfg", root / ".cfg" / "hosts.yml", root / "to_hidden" / "hosts.yml"):
        assert registry.resolve_readable(str(hidden)) is None, hidden  # hidden, as in the listing
    (root / "to_hidden").unlink()
    (root / ".cfg" / "hosts.yml").unlink()
    (root / ".cfg").rmdir()
    _add(root, other, enabled=False)
    assert registry.resolve_readable(str(root / "sub" / "m.safetensors")) is None  # disabled
    _add(root)
    (root / "sub" / "m.safetensors").unlink()
    (root / "sub").rmdir()
    (root / "escape.txt").unlink()
    (root / "to_other.safetensors").unlink()
    root.rmdir()
    assert registry.resolve_readable(str(root / "x")) is None  # missing location: no error


def _hf_cache(tmp_path: Path) -> tuple[Path, Path]:
    """The Hugging Face hub layout: snapshot files are relative symlinks into blobs/."""
    hub = tmp_path / "hf" / "hub"
    repo = hub / "models--org--toy"
    (repo / "blobs").mkdir(parents=True)
    (repo / "snapshots" / "rev1").mkdir(parents=True)
    save_file({"w": torch.zeros(2, 3)}, str(repo / "blobs" / "abc123"))
    (repo / "blobs" / "def456").write_text("hello", encoding="utf-8")
    snapshot = repo / "snapshots" / "rev1"
    (snapshot / "model.safetensors").symlink_to(Path("..") / ".." / "blobs" / "abc123")
    (snapshot / "README.md").symlink_to(Path("..") / ".." / "blobs" / "def456")
    return hub, snapshot


def test_hf_cache_layout(tmp_path: Path, client: TestClient) -> None:
    hub, snapshot = _hf_cache(tmp_path)
    assert registry.guess_kind(hub) == "huggingface_cache"
    _add(hub)
    hit = registry.resolve_readable(str(snapshot / "model.safetensors"))
    assert hit and hit.resolved.name == "abc123" and hit.requested.suffix == ".safetensors"
    listing = client.get("/api/fs/browse", params={"path": str(snapshot)}).json()
    assert [f["name"] for f in listing["files"]] == ["model.safetensors", "README.md"]
    assert listing["files"][0]["abs_path"] == str(snapshot / "model.safetensors")
    beside = client.get("/api/fs/browse", params={"path": str(snapshot / "model.safetensors")}).json()
    assert beside["current_rel"] == str(snapshot)  # the snapshot folder, not blobs/
    info = client.get("/api/model-files/inspect", params={"path": str(snapshot / "model.safetensors")})
    assert info.status_code == 200 and info.json()["tensors"][0]["shape"] == [2, 3]
    preview = client.get("/api/fs/preview", params={"path": str(snapshot / "README.md")}).json()
    assert preview["name"] == "README.md" and preview["content"] == "hello"


# ---- HTTP: settings ----

def test_settings_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    home = tmp_path / "home"
    (home / "ComfyUI" / "models" / "checkpoints").mkdir(parents=True)
    (home / "SwarmUI" / "Models").mkdir(parents=True)
    hub, _ = _hf_cache(tmp_path)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))

    assert client.get("/api/model-locations").json() == {"locations": [], "locked": False, "kinds": list(registry.KINDS)}
    check = client.post("/api/model-locations/check", json={"path": str(home / "ComfyUI" / "models")}).json()
    assert check == {"ok": True, "reason": None, "path": str(home / "ComfyUI" / "models"), "name": "ComfyUI",
                     "kind": "comfyui"}
    bad = client.post("/api/model-locations/check", json={"path": "/etc"}).json()
    assert bad["ok"] is False and "system folder" in bad["reason"] and bad["path"] is None

    presets = client.get("/api/model-locations/presets").json()["presets"]
    assert [(p["kind"], p["path"], p["ok"], p["added"]) for p in presets] == [
        ("huggingface_cache", str(hub), True, False), ("comfyui", str(home / "ComfyUI" / "models"), True, False),
        ("swarmui", str(home / "SwarmUI" / "Models"), True, False)]

    saved = client.put("/api/model-locations", json={"locations": [
        {"name": "Comfy", "path": str(home / "ComfyUI" / "models"), "kind": "comfyui"}]})
    assert saved.status_code == 200
    loc = saved.json()["locations"][0]
    assert {k: loc[k] for k in ("name", "kind", "enabled", "source", "locked", "exists", "error")} == {
        "name": "Comfy", "kind": "comfyui", "enabled": True, "source": "user", "locked": False, "exists": True,
        "error": None}
    assert [p["added"] for p in client.get("/api/model-locations/presets").json()["presets"]] == [False, True, False]
    refused = client.put("/api/model-locations", json={"locations": [{"path": "/etc"}]})
    assert refused.status_code == 400
    assert refused.json()["detail"]["errors"][0]["index"] == 0
    assert len(client.get("/api/model-locations").json()["locations"]) == 1


# ---- HTTP: reading inside a location ----

def test_browse_preview_inspect_in_a_location(tmp_path: Path, client: TestClient) -> None:
    root, outside = _folder(tmp_path, "comfy"), _folder(tmp_path, "outside")
    (outside / "x.txt").write_text("secret")
    save_file({"w": torch.zeros(1)}, str(outside / "a.safetensors"))
    (root / "loras").mkdir()
    save_file({"w": torch.zeros(4)}, str(root / "loras" / "a.safetensors"))
    (root / ".hidden").write_text("x")
    (root / "notes.txt").write_text("n" * 300000)
    (root / "escape").symlink_to(outside)
    (root / "x.db").write_bytes(b"")
    _add(root)

    body = client.get("/api/fs/browse", params={"path": str(root)}).json()
    assert body["read_only"] is True and body["location_name"] == "comfy" and body["parent_rel"] is None
    assert body["current_rel"] == body["workspace_path"] == body["abs_path"] == body["location_root"] == str(root)
    assert [d["name"] for d in body["dirs"]] == ["loras"] and [f["name"] for f in body["files"]] == ["notes.txt"]
    assert body["dirs"][0] == {"name": "loras", "rel_path": str(root / "loras"), "workspace_path": str(root / "loras"),
                               "abs_path": str(root / "loras"), "modified_at": body["dirs"][0]["modified_at"]}
    assert body["shortcuts"][-1] == {"label": "comfy", "rel": str(root), "location_id": registry.location_id(root),
                                     "read_only": True}
    inner = client.get("/api/fs/browse", params={"path": str(root / "loras" / "a.safetensors")}).json()
    assert inner["current_rel"] == str(root / "loras") and inner["parent_rel"] == str(root)
    assert inner["files"][0]["size_mb"] == 0.0
    assert client.get("/api/fs/browse", params={"path": str(root / "loras" / "new" / "b.safetensors")}).json()[
        "current_rel"] == str(root / "loras")
    assert client.get("/api/fs/browse", params={"path": str(outside)}).json()["current_rel"] == ""  # workspace root

    text = client.get("/api/fs/preview", params={"path": str(root / "notes.txt")}).json()
    assert text["truncated"] is True and len(text["content"]) == 262144 and text["size_bytes"] == 300000
    assert client.get("/api/fs/preview", params={"path": str(root / "loras" / "a.safetensors")}).status_code == 400
    assert client.get("/api/fs/preview", params={"path": str(root / "escape" / "x.txt")}).status_code in (403, 404)
    assert client.get("/api/fs/preview", params={"path": str(outside / "x.txt")}).status_code == 404
    assert client.get("/api/model-files/inspect", params={"path": str(root / "escape" / "a.safetensors")}).status_code == 404
    info = client.get("/api/model-files/inspect", params={"path": str(root / "loras" / "a.safetensors")})
    assert info.status_code == 200
    assert client.get("/api/model-files/inspect", params={"path": str(outside / "a.safetensors")}).status_code == 404

    (root / "logo.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>")
    svg = client.get("/api/fs/preview", params={"path": str(root / "logo.svg")})
    assert svg.status_code == 200 and svg.headers["content-type"].startswith("image/svg+xml")
    assert "default-src 'none'" in svg.headers["content-security-policy"]
    (root / "blob.log").write_bytes(b"\xff" * (2 * 1024 * 1024))  # bytes that decode to nothing: read up to a bound
    binary = client.get("/api/fs/preview", params={"path": str(root / "blob.log")}).json()
    assert binary["content"] == "" and binary["truncated"] is True

    _add(root, enabled=False)  # a disabled location is not read
    assert client.get("/api/fs/browse", params={"path": str(root)}).json()["current_rel"] == ""
    assert client.get("/api/fs/preview", params={"path": str(root / "notes.txt")}).status_code == 403  # refused
    assert client.get("/api/model-files/inspect", params={"path": str(root / "loras" / "a.safetensors")}).status_code == 404


def test_writes_and_download_refused_in_a_location(tmp_path: Path, client: TestClient) -> None:
    root = _folder(tmp_path, "comfy")
    (root / "m.txt").write_text("keep")
    (main.WORKSPACE_DIR / "models").mkdir()
    _add(root)
    before = sorted(p.name for p in root.rglob("*"))
    loc = str(root)
    file = str(root / "m.txt")
    calls = [
        client.get("/api/fs/download", params={"path": file}),
        client.post("/api/fs/mkdir", json={"parent_path": loc, "folder_name": "new"}),
        client.delete("/api/fs/delete", params={"path": file}),
        client.post("/api/fs/move", json={"sources": ["models"], "dest_dir": loc}),
        client.post("/api/fs/rename", json={"path": file, "new_name": "x.txt"}),
        client.post("/api/fs/write", json={"path": str(root / "n.txt"), "content": "x"}),
        client.post("/api/fs/copy", json={"sources": ["models"], "dest_dir": loc}),
        client.post("/api/fs/upload", data={"target_dir": loc}, files={"files": ("u.txt", b"u")}),
        client.post("/api/fs/upload-chunk", data={"upload_id": "u", "target_dir": loc, "filename": "u.txt",
                                                  "chunk_index": "0", "total_chunks": "1"},
                    files={"chunk": ("u.txt", b"u")}),
        client.delete("/api/storage/file", params={"path": file}),
        client.post("/api/storage/delete-batch", json={"paths": [file]}),
    ]
    assert [r.status_code for r in calls] == [403] * len(calls), [r.text for r in calls]
    moved = client.post("/api/fs/move", json={"sources": [file], "dest_dir": "models"}).json()
    copied = client.post("/api/fs/copy", json={"sources": [file], "dest_dir": "models"}).json()
    assert moved["moved"] == 0 and copied["copied"] == 0
    assert sorted(p.name for p in root.rglob("*")) == before and (root / "m.txt").read_text() == "keep"


# ---- nothing configured: the workspace behaves as before ----

def test_no_locations_keeps_workspace_behaviour(tmp_path: Path, client: TestClient) -> None:
    workspace = main.WORKSPACE_DIR
    (workspace / "notes.txt").write_text("a\r\nb" * 100000)
    body = client.get("/api/fs/browse").json()
    # the old fields, plus the totals and paging fields every listing carries now
    assert set(body) == {"current_rel", "workspace_path", "parent_rel", "shortcuts", "dirs", "files",
                         "total_dirs", "total_files", "counts", "offset", "next_offset"}
    assert body["shortcuts"] == [
        {"label": "Workspace", "rel": ""}, {"label": "Models", "rel": "models"},
        {"label": "Datasets", "rel": "datasets"}, {"label": "Runs / LoRAs", "rel": "runs"},
        {"label": "Plato's Keys", "rel": "platos_keys"}, {"label": "Cache", "rel": "cache"}]
    assert set(body["files"][0]) == {"name", "rel_path", "workspace_path", "size_mb", "modified_at"}
    text = client.get("/api/fs/preview", params={"path": "notes.txt"}).json()
    full = (workspace / "notes.txt").read_text(encoding="utf-8", errors="ignore")
    assert text == {"kind": "text", "name": "notes.txt", "content": full[:262144], "truncated": True,
                    "size_bytes": (workspace / "notes.txt").stat().st_size}
    outside = _folder(tmp_path, "elsewhere")
    (outside / "a.txt").write_text("x")
    assert client.get("/api/fs/browse", params={"path": str(outside)}).json()["current_rel"] == ""
    assert client.get("/api/fs/preview", params={"path": str(outside / "a.txt")}).status_code == 404
    assert client.get("/api/fs/browse", params={"path": "../../etc"}).status_code == 403
    written = client.post("/api/fs/write", json={"path": str(outside / "b.txt"), "content": "x"})
    assert written.status_code == 200 and not (outside / "b.txt").exists()  # an absolute path lands in the workspace


def test_workspace_link_into_a_location_is_browsed_as_that_location(tmp_path: Path, client: TestClient) -> None:
    comfy, other = _folder(tmp_path, "comfy"), _folder(tmp_path, "other")
    (comfy / "vae").mkdir()
    (main.WORKSPACE_DIR / "models").symlink_to(comfy)
    (main.WORKSPACE_DIR / "datasets").symlink_to(other)
    assert client.get("/api/fs/browse", params={"path": "models"}).status_code == 403  # no location: as before
    _add(comfy)
    for path in ("models", "./workspace/models"):
        body = client.get("/api/fs/browse", params={"path": path}).json()
        assert body["read_only"] is True and body["current_rel"] == str(comfy)
        assert [d["rel_path"] for d in body["dirs"]] == [str(comfy / "vae")]
    assert client.get("/api/fs/browse", params={"path": "models/vae"}).json()["current_rel"] == str(comfy / "vae")
    assert client.get("/api/fs/browse", params={"path": "datasets"}).status_code == 403  # a link to no location
    assert client.get("/api/fs/browse", params={"path": "../../etc"}).status_code == 403
    assert client.post("/api/fs/mkdir", json={"parent_path": "models", "folder_name": "x"}).status_code == 403
    assert not (comfy / "x").exists()
