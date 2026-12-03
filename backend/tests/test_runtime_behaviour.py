from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from latentflow.core import GraphCompiler, GraphEdge, GraphNode, GraphPayload
from latentflow.core.auth import issue_ws_ticket, verify_ws_ticket
from latentflow.engine.vlm_captioner import DEFAULT_ENDPOINTS
from latentflow.main import app


def test_websocket_ticket_works_behind_a_host_rewriting_proxy(monkeypatch) -> None:
    monkeypatch.setenv("LATENTFLOW_AUTH_ENABLED", "true")
    monkeypatch.setenv("LATENTFLOW_PASSWORD", "pw")
    client = TestClient(app)
    assert client.get("/api/auth/ws-ticket").status_code == 401
    client.post("/api/auth/login", json={"password": "pw"})
    ticket = client.get("/api/auth/ws-ticket").json()["ticket"]
    proxied = {"origin": "https://abc-8000.proxy.example", "host": "10.0.0.1:8000"}
    with client.websocket_connect(f"/ws/telemetry?ticket={ticket}", headers=proxied) as ws:
        assert ws.receive_json()["type"] == "connected"
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/telemetry?ticket=1.bad", headers=proxied) as ws:
            ws.receive_json()
    assert not verify_ws_ticket(issue_ws_ticket(now=time.time() - 3600))


def test_no_vlm_default_endpoint_points_at_latentflow_itself() -> None:
    assert not [k for k, v in DEFAULT_ENDPOINTS.items() if ":8000/" in v]


def test_up_to_suffix_does_not_accumulate() -> None:
    graph = GraphPayload(name="Flow [Up To: Probe] (ab12) [Up To: Probe] (cd34)",
                         nodes=[GraphNode(id="a", type="gpu_device"), GraphNode(id="p", type="data_preview")],
                         edges=[GraphEdge(id="e", source="a", source_handle="device", target="p", target_handle="data")])
    name = GraphCompiler.slice_upstream(graph, "p").name
    assert name.count("[Up To:") == 1 and name.startswith("Flow [Up To:")
