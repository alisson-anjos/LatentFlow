from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi.testclient import TestClient

from latentflow.core.database import db_get_info, db_list_runs, init_db
from latentflow.main import app


def test_sqlite_workspaces_and_run_history(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "test_latentflow.db"
    monkeypatch.setenv("LATENTFLOW_DB_PATH", str(db_file))
    init_db()

    client = TestClient(app)

    # 1. Save and retrieve workspaces (tabs) from SQLite
    tabs_payload = [
        {
            "tab_id": "tab_gpu0",
            "name": "H3 LoRA (GPU 0)",
            "modality": "image",
            "is_active": True,
            "graph": {"nodes": [{"id": "n1", "type": "dataset_loader", "position": {"x": 0, "y": 0}, "params": {}}], "edges": []},
        },
        {
            "tab_id": "tab_gpu1",
            "name": "Dataset Forge",
            "modality": "video",
            "is_active": False,
            "graph": {"nodes": [], "edges": []},
        },
    ]
    res_save = client.put("/api/workspaces", json=tabs_payload)
    assert res_save.status_code == 200
    assert res_save.json()["saved"] == 2

    res_get = client.get("/api/workspaces")
    assert res_get.status_code == 200
    rows = res_get.json()
    assert len(rows) == 2
    assert rows[0]["tab_id"] == "tab_gpu0"
    assert rows[0]["is_active"] is True

    # 2. Missing local dataset folder MUST be blocked by pre-flight check (400)
    bad_graph = {
        "name": "Missing Dataset Check",
        "tab_id": "tab_gpu0",
        "modality": "image",
        "nodes": [
            {"id": "ds", "type": "dataset_loader", "position": {"x": 0, "y": 0}, "params": {"source_type": "local_folder", "source_uri": "./workspace/datasets/does_not_exist"}},
        ],
        "edges": [],
    }
    res_blocked = client.post("/api/train/start", json=bad_graph)
    assert res_blocked.status_code == 400
    assert "Pre-flight check failed" in res_blocked.json()["detail"]["message"]

    # 2b. With a real dataset folder on disk, run succeeds and persists in SQLite runs + metrics
    from PIL import Image
    real_ds = tmp_path / "real_ds"
    real_ds.mkdir()
    Image.new("RGB", (32, 32), color=(120, 180, 220)).save(real_ds / "sample.png")
    graph = {
        "name": "SQLite Persistence Check",
        "tab_id": "tab_gpu0",
        "modality": "image",
        "nodes": [
            {"id": "ds", "type": "dataset_loader", "position": {"x": 0, "y": 0}, "params": {"source_type": "local_folder", "source_uri": str(real_ds)}},
            {"id": "tr", "type": "trainer_engine", "position": {"x": 200, "y": 0}, "params": {"max_steps": 4}},
        ],
        "edges": [],
        "target_node_id": "ds",
    }
    res_start = client.post("/api/train/start", json=graph)
    assert res_start.status_code == 200
    run_id = res_start.json()["run_id"]

    # Wait briefly for fast run or stop it cleanly
    time.sleep(0.25)
    client.post("/api/train/stop?tab_id=tab_gpu0")

    hist = client.get("/api/runs/history").json()
    assert any(r["run_id"] == run_id for r in hist)

    detail = client.get(f"/api/runs/{run_id}").json()
    assert detail["run_id"] == run_id
    assert "SQLite Persistence Check" in detail["workflow_name"]
    assert detail["graph"] is not None
    assert detail["target_node_id"] == "ds"

    # 3. DB info endpoint reports counts and path
    info = client.get("/api/db/info").json()
    assert info["path"] == str(db_file)
    assert info["counts"]["runs"] >= 1
    assert info["counts"]["workspaces"] == 2

    # 4. Delete run from history
    res_del = client.delete(f"/api/runs/{run_id}")
    assert res_del.status_code == 200
    assert res_del.json()["removed"] is True
    assert not any(r["run_id"] == run_id for r in db_list_runs())


def test_sqlite_integrations_config_persists(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "test_config.db"
    monkeypatch.setenv("LATENTFLOW_DB_PATH", str(db_file))
    init_db()

    client = TestClient(app)
    res = client.post("/api/integrations", json={"huggingface": {"models_dir": "/custom/models/dir"}})
    assert res.status_code == 200
    assert res.json()["huggingface"]["models_dir"] == "/custom/models/dir"

    res2 = client.get("/api/integrations")
    assert res2.status_code == 200
    assert res2.json()["huggingface"]["models_dir"] == "/custom/models/dir"
    assert db_get_info()["counts"]["app_config"] >= 1


def test_dataset_iteration_modes_and_cursor_reset(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image
    from latentflow.engine.dataset_stream import resolve_dataset_selection

    db_file = tmp_path / "test_cursor.db"
    monkeypatch.setenv("LATENTFLOW_DB_PATH", str(db_file))
    init_db()

    ds_dir = tmp_path / "imgs"
    ds_dir.mkdir()
    for i in range(6):
        Image.new("RGB", (32, 32), color=(i * 40, 100, 180)).save(ds_dir / f"img_{i:02d}.png")

    # First 3
    s_first = resolve_dataset_selection("ds_1", {"source_uri": str(ds_dir), "iteration_mode": "first_n", "item_limit": 3, "batch_size": 1})
    assert [f.name for f in s_first.files] == ["img_00.png", "img_01.png", "img_02.png"]
    assert s_first.total_steps == 3

    # Last 2
    s_last = resolve_dataset_selection("ds_1", {"source_uri": str(ds_dir), "iteration_mode": "last_n", "item_limit": 2, "batch_size": 1})
    assert [f.name for f in s_last.files] == ["img_04.png", "img_05.png"]
    assert s_last.total_steps == 2

    # All once with batch_size=2 -> 3 steps
    s_all = resolve_dataset_selection("ds_1", {"source_uri": str(ds_dir), "iteration_mode": "all_once", "batch_size": 2})
    assert len(s_all.files) == 6
    assert s_all.total_steps == 3

    # Resume cursor persists across runs and resets via API
    s_cur1 = resolve_dataset_selection("ds_cursor", {"source_uri": str(ds_dir), "iteration_mode": "fixed_count", "item_limit": 2, "resume_cursor": True})
    assert [f.name for f in s_cur1.files] == ["img_00.png", "img_01.png"]
    s_cur1.save_next_cursor(2)

    s_cur2 = resolve_dataset_selection("ds_cursor", {"source_uri": str(ds_dir), "iteration_mode": "fixed_count", "item_limit": 2, "resume_cursor": True})
    assert [f.name for f in s_cur2.files] == ["img_02.png", "img_03.png"]

    client = TestClient(app)
    res_reset = client.post("/api/dataset/reset-cursor/ds_cursor")
    assert res_reset.status_code == 200
    assert res_reset.json()["cursor"]["cursor"] == 0


def test_architecture_specs_and_tensor_mismatch_detection() -> None:
    from latentflow.core.compiler import GraphCompiler
    from latentflow.core.types import GraphEdge, GraphNode, GraphPayload

    client = TestClient(app)
    res = client.get("/api/architectures")
    assert res.status_code == 200
    data = res.json()
    assert "vae" in data and "text_encoder" in data and "dit_model" in data and "perceptual_loss" in data
    assert data["vae"]["MiniMax-H3 Image VAE (24ch 16x CNN/ViT)"]["latent_channels"] == 24
    assert data["vae"]["FLUX.2 32ch VAE (32ch 8x Patch-128)"]["latent_channels"] == 32

    # Wire incompatible SDXL 4ch VAE into MiniMax-H3-Image (24ch)
    graph = GraphPayload(
        name="Mismatch Check",
        nodes=[
            GraphNode(id="vae", type="vae_encoder", params={"vae_type": "SDXL 4ch VAE (4ch 8x KL-f8)"}),
            GraphNode(id="dit", type="dit_model", params={"architecture": "MiniMax-H3-Image"}),
        ],
        edges=[
            GraphEdge(id="e1", source="vae", source_handle="latent", target="dit", target_handle="latent"),
        ],
    )
    result = GraphCompiler.validate(graph)
    assert any("Latent channel mismatch" in i.message and "4ch" in i.message and "24ch" in i.message for i in result.issues)


def test_tensor_adapter_bridges_incompatible_architectures() -> None:
    from latentflow.core.compiler import GraphCompiler
    from latentflow.core.types import GraphEdge, GraphNode, GraphPayload

    # Bridge SDXL 4ch VAE -> Tensor Adapter (target=24ch) -> MiniMax-H3-Image (24ch)
    bridged = GraphPayload(
        name="Bridged 4ch to 24ch",
        nodes=[
            GraphNode(id="vae", type="vae_encoder", params={"vae_type": "SDXL 4ch VAE (4ch 8x KL-f8)"}),
            GraphNode(id="adp", type="tensor_adapter", params={"adapter_kind": "mlp_connector", "target_channels_or_dim": 24}),
            GraphNode(id="dit", type="dit_model", params={"architecture": "MiniMax-H3-Image"}),
        ],
        edges=[
            GraphEdge(id="e1", source="vae", source_handle="latent", target="adp", target_handle="latent"),
            GraphEdge(id="e2", source="adp", source_handle="latent", target="dit", target_handle="latent"),
        ],
    )
    res_ok = GraphCompiler.validate(bridged)
    assert not any("mismatch" in i.message.lower() for i in res_ok.issues)

    # Wrong adapter target dim (16 instead of 24) should warn with exact fix
    bad_adapter = GraphPayload(
        name="Bad Adapter Target",
        nodes=[
            GraphNode(id="vae", type="vae_encoder", params={"vae_type": "SDXL 4ch VAE (4ch 8x KL-f8)"}),
            GraphNode(id="adp", type="tensor_adapter", params={"adapter_kind": "conv1x1_proj", "target_channels_or_dim": 16}),
            GraphNode(id="dit", type="dit_model", params={"architecture": "MiniMax-H3-Image"}),
        ],
        edges=[
            GraphEdge(id="e1", source="vae", source_handle="latent", target="adp", target_handle="latent"),
            GraphEdge(id="e2", source="adp", source_handle="latent", target="dit", target_handle="latent"),
        ],
    )
    res_warn = GraphCompiler.validate(bad_adapter)
    assert any("Set 'Target Channels / Dim' to 24" in i.message for i in res_warn.issues)
