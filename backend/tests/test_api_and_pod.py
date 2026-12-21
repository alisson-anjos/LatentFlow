import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from latentflow.main import app


def test_core_api_endpoints():
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    nodes = client.get("/api/nodes").json()
    assert len(nodes) >= 22
    models = client.get("/api/models").json()
    assert len(models) >= 4
    templates = client.get("/api/templates").json()
    assert len(templates) >= 5
    integ = client.get("/api/integrations").json()
    assert {"huggingface", "wandb", "openai", "anthropic", "ollama", "lmstudio", "runpod", "vastai"}.issubset(
        set(integ.keys())
    )


def test_node_validator_local_safetensors_and_custom_loss(tmp_path: Path):
    client = TestClient(app)
    fake_st = tmp_path / "h3_dit.safetensors"
    fake_st.write_bytes(b"0" * 1024)

    ok_res = client.post(
        "/api/node/validate",
        json={
            "node_type": "dit_model",
            "params": {"model_source": "local_safetensors_or_folder", "local_model_path": str(fake_st)},
        },
    ).json()
    assert ok_res["valid"] is True
    assert ".safetensors" in ok_res["message"]

    bad_res = client.post(
        "/api/node/validate",
        json={
            "node_type": "dit_model",
            "params": {"model_source": "local_safetensors_or_folder", "local_model_path": "/nonexistent/model.safetensors"},
        },
    ).json()
    assert bad_res["valid"] is False

    loss_bad = client.post(
        "/api/node/validate",
        json={"node_type": "custom_loss", "params": {"formula": "__import__('os').system('id')"}},
    ).json()
    assert loss_bad["valid"] is False


def test_dataset_zip_upload_and_extract(tmp_path: Path, monkeypatch):
    import latentflow.main as main_mod

    monkeypatch.setattr(main_mod, "DATASETS_DIR", tmp_path)
    client = TestClient(app)

    # Create a real in-memory zip with 1 PNG + 1 matching .txt caption
    img_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 80, 200)).save(img_buf, format="PNG")
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("sample_01.png", img_buf.getvalue())
        zf.writestr("sample_01.txt", "a cinematic portrait of ohwx")
    zip_buf.seek(0)

    res = client.post(
        "/api/datasets/upload",
        data={"dataset_name": "pod_test_ds"},
        files={"files": ("dataset.zip", zip_buf.getvalue(), "application/zip")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["images"] == 1
    assert body["captions"] == 1
    assert (tmp_path / "pod_test_ds" / "sample_01.png").exists()


def test_auth_middleware_when_enabled(monkeypatch):
    monkeypatch.setenv("LATENTFLOW_AUTH_ENABLED", "true")
    monkeypatch.setenv("LATENTFLOW_PASSWORD", "super-secret-pod")
    client = TestClient(app)

    # Health & auth/status stay public
    assert client.get("/api/health").status_code == 200
    st = client.get("/api/auth/status").json()
    assert st["auth_enabled"] is True
    assert st["authenticated"] is False

    # Protected route rejects without login
    assert client.get("/api/nodes").status_code == 401

    # Wrong password rejected
    assert client.post("/api/auth/login", json={"password": "wrong"}).status_code == 401

    # Correct password unlocks session
    login = client.post("/api/auth/login", json={"password": "super-secret-pod"})
    assert login.status_code == 200
    token = login.json()["token"]
    assert client.get("/api/nodes", headers={"Authorization": f"Bearer {token}"}).status_code == 200


def test_websocket_requires_auth_and_same_origin(monkeypatch):
    from starlette.websockets import WebSocketDisconnect

    monkeypatch.setenv("LATENTFLOW_AUTH_ENABLED", "true")
    monkeypatch.setenv("LATENTFLOW_PASSWORD", "super-secret-pod")
    client = TestClient(app)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/telemetry") as ws:
            ws.receive_json()
    client.post("/api/auth/login", json={"password": "super-secret-pod"})
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/telemetry", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()
    with client.websocket_connect("/ws/telemetry") as ws:
        assert ws.receive_json()


def test_telemetry_socket_answers_the_heartbeat():
    """The page pings the socket; a pong proves the connection still delivers (a proxy may drop it silently)."""
    with TestClient(app).websocket_connect("/ws/telemetry") as ws:
        assert ws.receive_json()["type"] == "connected"
        ws.send_text("ping")
        assert ws.receive_json() == {"type": "pong"}


def test_no_default_password(monkeypatch):
    monkeypatch.setenv("LATENTFLOW_AUTH_ENABLED", "true")
    monkeypatch.delenv("LATENTFLOW_PASSWORD", raising=False)
    monkeypatch.delenv("LATENTFLOW_AUTH_TOKEN", raising=False)
    assert TestClient(app).post("/api/auth/login", json={"password": "latentflow"}).status_code == 401


def test_chained_queue_enqueue_and_cancel():
    import asyncio
    from latentflow.core import GraphCompiler, GraphEdge, GraphNode, GraphPayload
    from latentflow.engine import TrainingManager

    def _tiny_plan(name: str, steps: int = 2):
        g = GraphPayload(
            name=name,
            modality="image",
            nodes=[
                GraphNode(id="ds", type="dataset_loader"),
                GraphNode(id="tr", type="trainer_engine", params={"max_steps": steps, "simulation_mode": True}),
            ],
            edges=[],
        )
        return GraphCompiler.compile(g)

    async def _run():
        mgr = TrainingManager()
        order: list[str] = []

        async def track(ev: dict):
            if ev.get("type") == "run_started":
                order.append(ev["workflow_name"])

        mgr.add_listener(track)
        await mgr.enqueue(_tiny_plan("Stage 1: Dataset Forge", 2), tab_id="t1")
        await mgr.enqueue(_tiny_plan("Stage 2: H3 Training", 2), tab_id="t2")
        if mgr._queue_worker_task:
            await mgr._queue_worker_task
        return order

    executed = asyncio.run(_run())
    assert executed == ["Stage 1: Dataset Forge", "Stage 2: H3 Training"]


def test_template_gallery_survives_one_broken_template(monkeypatch) -> None:
    """A template that cannot be annotated is skipped; the rest of the gallery is still served."""
    import latentflow.main as main_mod

    good = {"id": "good_template", "nodes": []}
    broken = {"id": "broken_template", "nodes": [{"params": {}}]}  # node without id/type
    monkeypatch.setattr(main_mod, "get_custom_module_templates", lambda: [broken, good])

    response = TestClient(app).get("/api/templates")
    assert response.status_code == 200
    ids = [item.get("id") for item in response.json()]
    assert "good_template" in ids
    assert "broken_template" not in ids
