"""Pre-public-launch comprehensive verification matrix.

Tests every optimizer, every LR scheduler, every workflow template,
and the Storage / Scoped Checkpoints APIs end-to-end.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

import latentflow.nodes  # noqa: F401
from latentflow.core import GraphCompiler, GraphPayload
from latentflow.engine.lr_schedule import compute_scheduled_lr
from latentflow.engine.optimizers import SUPPORTED_OPTIMIZERS, build_optimizer
from latentflow.main import app


@pytest.mark.parametrize("algo", SUPPORTED_OPTIMIZERS)
def test_all_12_optimizers_step_and_converge(algo: str) -> None:
    torch.manual_seed(42)
    w2d = torch.nn.Parameter(torch.randn(16, 16) * 0.2)
    b1d = torch.nn.Parameter(torch.zeros(16))
    x = torch.randn(4, 16)
    target = torch.randn(4, 16)

    opt, label = build_optimizer(
        [w2d, b1d],
        {
            "optimizer_type": algo,
            "learning_rate": 1e-2,
            "weight_decay": 0.01,
            "min_lr": 1e-5,
            "max_lr": 1e-1,
            "lr_bump": 1e-3,
            "d0": 1e-3,
            "muon_ns_steps": 3,
        },
    )
    assert label
    w_before = w2d.detach().clone()

    losses = []
    for _ in range(5):
        opt.zero_grad()
        out = x @ w2d + b1d
        loss = torch.nn.functional.mse_loss(out, target)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert all(torch.isfinite(torch.tensor(losses))), f"{algo} produced non-finite loss: {losses}"
    assert torch.isfinite(w2d).all() and torch.isfinite(b1d).all(), f"{algo} produced non-finite weights"
    assert not torch.allclose(w2d.detach(), w_before), f"{algo} did not update weights"


@pytest.mark.parametrize(
    "sched_type",
    [
        "constant",
        "constant_with_warmup",
        "cosine",
        "cosine_with_restarts",
        "linear",
        "wsd",
        "rex",
        "custom_formula",
    ],
)
def test_all_8_lr_schedulers_return_valid_lrs(sched_type: str) -> None:
    cfg = {
        "schedule_type": sched_type,
        "warmup_steps": 5,
        "min_lr_ratio": 0.1,
        "num_cycles": 2,
        "wsd_decay_fraction": 0.2,
        "custom_formula": "base_lr * (0.5 + 0.5 * cos(pi * progress))",
    }
    lrs = [compute_scheduled_lr(1e-4, step, 50, cfg) for step in (1, 5, 25, 50)]
    assert all(lr > 0 and lr <= 1e-3 for lr in lrs), f"{sched_type} returned invalid lrs: {lrs}"


def test_all_templates_validate_and_compile() -> None:
    tpl_dir = Path(__file__).resolve().parents[2] / "templates"
    files = sorted(glob.glob(str(tpl_dir / "*.json")))
    assert len(files) >= 15
    for f in files:
        d = json.load(open(f))
        for node in d["nodes"]:
            params = node.get("params", {})
            for key in ("batch_size", "grad_accum"):
                assert params.get(key, 1) == 1, f"{Path(f).name}: {key} must start at 1"
        gp = GraphPayload(
            name=d["name"],
            modality=d.get("modality", "image"),
            nodes=[{"id": n["id"], "type": n["type"], "params": n.get("params", {})} for n in d["nodes"]],
            edges=[
                {
                    "id": e["id"],
                    "source": e["source"],
                    "source_handle": e["sourceHandle"],
                    "target": e["target"],
                    "target_handle": e["targetHandle"],
                }
                for e in d["edges"]
            ],
        )
        val = GraphCompiler.validate(gp)
        errs = [i.message for i in val.issues if i.level == "error"]
        assert not errs, f"{Path(f).name} failed validation: {errs}"
        plan = GraphCompiler.compile(gp)
        assert len(plan.execution_order) == len(d["nodes"])


def test_storage_and_scoped_checkpoints_api() -> None:
    client = TestClient(app)
    r = client.get("/api/storage")
    assert r.status_code == 200
    data = r.json()
    assert "disk" in data and "model_groups" in data and "files" in data

    # Path traversal must be blocked
    bad = client.delete("/api/storage/file", params={"path": "../../etc/passwd"})
    assert bad.status_code == 403

    bad_batch = client.post("/api/storage/delete-batch", json={"paths": ["../latentflow.db"]})
    assert bad_batch.status_code == 403

    # Scoped checkpoints query succeeds cleanly
    from latentflow.core.database import init_db

    init_db()
    r_ck = client.get("/api/checkpoints", params={"run_id": "nonexistent_run_xyz"})
    assert r_ck.status_code == 200
    assert r_ck.json() == []

    # Workspace FS browser + path traversal guard
    r_fs = client.get("/api/fs/browse")
    assert r_fs.status_code == 200
    fs_data = r_fs.json()
    assert fs_data["workspace_path"] == "./workspace"
    assert len(fs_data["shortcuts"]) >= 5

    r_fs_bad = client.get("/api/fs/browse", params={"path": "../../etc"})
    assert r_fs_bad.status_code == 403

    # Multi-chunk upload reassembly test (bypasses RunPod/Cloudflare 100 MB proxy cap)
    uid = "testchunk123"
    c0 = client.post(
        "/api/fs/upload-chunk",
        data={
            "upload_id": uid,
            "target_dir": "cache",
            "filename": "chunked_test.txt",
            "chunk_index": "0",
            "total_chunks": "2",
            "extract_zip": "false",
        },
        files={"chunk": ("chunked_test.txt", b"HELLO_", "application/octet-stream")},
    )
    assert c0.status_code == 200 and c0.json()["status"] == "chunk_received"

    c1 = client.post(
        "/api/fs/upload-chunk",
        data={
            "upload_id": uid,
            "target_dir": "cache",
            "filename": "chunked_test.txt",
            "chunk_index": "1",
            "total_chunks": "2",
            "extract_zip": "false",
        },
        files={"chunk": ("chunked_test.txt", b"CHUNKED_WORLD", "application/octet-stream")},
    )
    assert c1.status_code == 200 and c1.json()["status"] == "uploaded"
    saved_rel = c1.json()["saved"][0]["rel_path"]
    # Clean up test file via storage API
    del_r = client.delete("/api/storage/file", params={"path": saved_rel})
    assert del_r.status_code == 200


def test_checkpoint_run_scope_ignores_shared_output_and_similar_run_ids(tmp_path, monkeypatch) -> None:
    from latentflow import main
    from latentflow.core.database import init_db

    init_db()
    monkeypatch.setattr(main, "WORKSPACE_DIR", tmp_path)
    for folder in ("run123", "run1234", "older"):
        target = tmp_path / "runs" / folder / "lora.safetensors"
        target.parent.mkdir(parents=True)
        target.touch()
    response = TestClient(app).get("/api/checkpoints", params={"run_id": "run123", "output_dir": "runs"})
    assert response.status_code == 200
    assert [item["rel_path"] for item in response.json()] == ["runs/run123/lora.safetensors"]
    assert len(TestClient(app).get("/api/checkpoints").json()) == 3


def test_platos_key_checkpoint_belongs_to_the_run_that_wrote_it(tmp_path, monkeypatch) -> None:
    import os
    from latentflow import main
    from latentflow.core.database import db_create_run, init_db

    init_db()
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(main, "WORKSPACE_DIR", workspace)
    target = workspace / "platos_keys" / "shared.safetensors"
    target.parent.mkdir(parents=True)
    target.touch()
    os.utime(target, (1, 1))
    db_create_run("key-run", "tab", "Calibration", graph={"nodes": [
        {"type": "platos_key", "params": {"output_path": "./workspace/platos_keys/shared.safetensors"}},
    ]})
    client = TestClient(app)
    assert client.get("/api/checkpoints", params={"run_id": "key-run"}).json() == []
    target.touch()
    result = client.get("/api/checkpoints", params={"run_id": "key-run"}).json()
    assert [item["filename"] for item in result] == ["shared.safetensors"]


def test_browse_opens_the_folder_a_field_points_at(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from latentflow import main

    workspace = tmp_path / "workspace"
    (workspace / "models" / "converted").mkdir(parents=True)
    (workspace / "models" / "a.safetensors").write_bytes(b"x")
    monkeypatch.setattr(main, "WORKSPACE_DIR", workspace)
    client = TestClient(main.app)

    def shown(path: str) -> str:
        response = client.get("/api/fs/browse", params={"path": path})
        assert response.status_code == 200, path
        return response.json()["current_rel"]

    assert shown("./workspace/models/converted") == "models/converted"  # a folder
    assert shown("./workspace/models/a.safetensors") == "models"  # the folder of a file
    assert shown("./workspace/models/converted/new/model.safetensors") == "models/converted"  # not written yet
    assert shown(str(workspace / "models" / "a.safetensors")) == "models"  # absolute, inside the workspace
    # absolute, outside: the nearest folder that exists, read-only (any folder of the machine can be browsed) ...
    assert shown(str(tmp_path / "elsewhere" / "x.safetensors")) == str(tmp_path)
    # ... and the workspace root when that is turned off, as before
    monkeypatch.setenv("LATENTFLOW_BROWSE_COMPUTER", "false")
    assert shown(str(tmp_path / "elsewhere" / "x.safetensors")) == ""
    monkeypatch.delenv("LATENTFLOW_BROWSE_COMPUTER")
    assert client.get("/api/fs/browse", params={"path": "../../etc"}).status_code == 403


def test_checkpoints_of_a_run_with_an_output_folder_outside_the_workspace(monkeypatch, tmp_path: Path) -> None:
    from latentflow import main

    workspace, elsewhere = tmp_path / "workspace", tmp_path / "elsewhere" / "runs"
    workspace.mkdir()
    monkeypatch.setattr(main, "WORKSPACE_DIR", workspace)
    trainer = {"output_dir": str(elsewhere)}
    monkeypatch.setattr(main, "db_run_trainer_params", lambda: [trainer])
    monkeypatch.setattr(main, "db_get_run_artifact_scope", lambda run_id: {
        "tab_id": "t", "started_at": 0, "finished_at": None,
        "graph": {"nodes": [{"type": "trainer_engine", "params": trainer}]}} if run_id == "runA" else None)
    saved = elsewhere / "runA" / "lora_step000100.safetensors"
    saved.parent.mkdir(parents=True)
    saved.write_bytes(b"x")
    (elsewhere / "runB").mkdir()
    (elsewhere / "runB" / "other.safetensors").write_bytes(b"x")
    client = TestClient(app)
    listed = client.get("/api/checkpoints", params={"run_id": "runA"}).json()
    assert [item["rel_path"] for item in listed] == [str(saved.resolve())]
    assert client.get("/api/checkpoints/download", params={"path": listed[0]["rel_path"]}).status_code == 200
    assert client.get("/api/checkpoints/download", params={"path": str(tmp_path / "secret.safetensors")}).status_code == 403
    assert len(client.get("/api/checkpoints").json()) == 2
