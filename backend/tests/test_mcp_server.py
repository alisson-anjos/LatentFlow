from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient

from latentflow.core.database import init_db
from latentflow.main import app
from latentflow.mcp_server import LatentFlowClient, MCP_TOOLS, handle_jsonrpc_message


class _StubClient(LatentFlowClient):
    """Routes MCP client HTTP calls directly into FastAPI TestClient (no network needed)."""

    def __init__(self, test_client: TestClient) -> None:
        super().__init__(base_url="http://testserver", password="")
        self._tc = test_client

    def request_json(self, method: str, path: str, payload: Any | None = None, timeout: int = 30) -> Any:
        resp = self._tc.request(method, path, json=payload)
        assert resp.status_code < 400, f"HTTP {resp.status_code}: {resp.text}"
        return resp.json()


def test_mcp_initialize_and_list_tools() -> None:
    tc = TestClient(app)
    client = _StubClient(tc)

    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, client)
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "latentflow-mcp"

    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, client)
    assert list_resp is not None
    names = [t["name"] for t in list_resp["result"]["tools"]]
    assert len(names) == len(MCP_TOOLS)
    assert "latentflow_push_workflow_to_ui" in names
    assert "latentflow_start_training" in names
    assert "latentflow_upload_ref_image" in names


def test_mcp_push_workflow_to_ui_persists_and_lists() -> None:
    init_db()
    with TestClient(app) as tc:
        client = _StubClient(tc)

        push_resp = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "latentflow_push_workflow_to_ui",
                    "arguments": {
                        "tab_id": "mcp_demo_tab",
                        "name": "MCP Live Workflow",
                        "modality": "image",
                        "nodes": [
                            {"id": "ds1", "type": "dataset_loader", "position": {"x": 40, "y": 80}, "params": {"modality": "image"}},
                            {"id": "dit1", "type": "dit_model", "position": {"x": 400, "y": 80}, "params": {"architecture": "MiniMax-H3-Image"}},
                        ],
                        "edges": [
                            {"id": "e1", "source": "ds1", "source_handle": "media", "target": "dit1", "target_handle": "latent"},
                        ],
                    },
                },
            },
            client,
        )
        assert push_resp is not None
        assert push_resp["result"]["isError"] is False, push_resp["result"]["content"]
        parsed = json.loads(push_resp["result"]["content"][0]["text"])
        assert parsed["status"] == "pushed"
        assert parsed["tab_id"] == "mcp_demo_tab"
        assert parsed["nodes"] == 2
        assert parsed["edges"] == 1

        # Verify it was persisted in SQLite workspaces
        ws = tc.get("/api/workspaces").json()
        assert any(w["tab_id"] == "mcp_demo_tab" and w["name"] == "MCP Live Workflow" for w in ws)


def test_mcp_start_training_forwards_target_node() -> None:
    class RecordingClient(LatentFlowClient):
        def request_json(self, method, path, payload=None, timeout=30):
            assert (method, path) == ("POST", "/api/train/start")
            return payload

    tool = next(tool for tool in MCP_TOOLS if tool["name"] == "latentflow_start_training")
    assert "target_node_id" in tool["inputSchema"]["properties"]
    response = handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": tool["name"],
            "arguments": {
                "name": "Inspect image", "tab_id": "mcp_preview", "target_node_id": "probe",
                "nodes": [{"id": "probe", "type": "data_preview"}], "edges": [],
            },
        },
    }, RecordingClient(base_url="http://testserver", password=""))
    assert response is not None and not response["result"]["isError"]
    payload = json.loads(response["result"]["content"][0]["text"])
    assert payload["target_node_id"] == "probe" and payload["tab_id"] == "mcp_preview"
