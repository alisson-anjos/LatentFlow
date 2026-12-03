"""Tests for the modular ``latentflow.assistant.mcp`` package and API endpoints."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from latentflow.assistant import mcp as assistant_mcp
from latentflow.assistant.mcp import registry, transports
from latentflow.main import app


def _clear_ui_servers() -> None:
    from latentflow.core.database import db_set_config, init_db

    init_db()
    db_set_config("assistant_mcp_servers", [])
    transports.clear_cache()


def test_mcp_server_config_validation_and_redaction() -> None:
    assert assistant_mcp.validate_server_name("my_mcp-1") == "my_mcp-1"
    with pytest.raises(ValueError):
        assistant_mcp.validate_server_name("bad name!")
    assert assistant_mcp.validate_http_url("https://huggingface.co/mcp") == "https://huggingface.co/mcp"
    with pytest.raises(ValueError):
        assistant_mcp.validate_http_url("file:///bin/sh")

    cfg = assistant_mcp.MCPServerConfig(
        name="custom",
        transport="http",
        url="https://example.com/mcp",
        headers={"Authorization": "Bearer super-secret"},
        read_only=True,
        source="ui",
    )
    pub = cfg.to_public_dict()
    assert pub["has_auth"] is True
    assert "super-secret" not in json.dumps(pub)


def test_mcp_api_crud_toggle_and_live_probe(monkeypatch) -> None:
    _clear_ui_servers()
    monkeypatch.setattr(registry, "config_file", lambda: Path("/nonexistent/assistant_mcp.json"))

    class FakeResp:
        def __init__(self, status: int, body: str, headers: dict[str, str]):
            self.status_code = status
            self._body = body
            self.headers = headers

        @property
        def text(self) -> str:
            return self._body

        def json(self):
            return json.loads(self._body)

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError("http error")

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, headers=None, json=None):
            import json as _json

            method = (json or {}).get("method")
            rid = (json or {}).get("id")
            if method == "initialize":
                return FakeResp(200, _json.dumps({"jsonrpc": "2.0", "id": rid, "result": {}}), {"mcp-session-id": "s1"})
            if method == "notifications/initialized":
                return FakeResp(202, "", {})
            return FakeResp(
                200,
                _json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": rid,
                        "result": {
                            "tools": [
                                {"name": "search_docs", "description": "Read docs", "annotations": {"readOnlyHint": True}},
                            ]
                        },
                    }
                ),
                {"content-type": "application/json"},
            )

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)

    client = TestClient(app)
    try:
        # Built-in Hugging Face MCP is listed and enabled by default
        initial = client.get("/api/assistant/mcp/servers").json()
        assert any(s["name"] == "huggingface" and s["enabled"] is True and s["source"] == "builtin" for s in initial)

        # Reject non-HTTP URLs and reserved built-in name
        bad_url = client.post("/api/assistant/mcp/servers", json={"name": "local", "url": "stdio://bash"})
        assert bad_url.status_code == 422
        bad_name = client.post("/api/assistant/mcp/servers", json={"name": "huggingface", "url": "https://x.test/mcp"})
        assert bad_name.status_code == 422

        # Create remote HTTP MCP server cleanly with masked auth
        created = client.post(
            "/api/assistant/mcp/servers",
            json={"name": "docs_remote", "url": "https://docs.example.com/mcp", "auth_token": "tok_abc", "read_only": True},
        )
        assert created.status_code == 200
        body = created.json()
        assert body["name"] == "docs_remote" and body["has_auth"] is True and "tok_abc" not in json.dumps(body)

        # Toggle off & back on
        toggled = client.post("/api/assistant/mcp/servers/docs_remote/toggle", json={"enabled": False})
        assert toggled.status_code == 200 and toggled.json()["enabled"] is False

        # Probe / test returns discovered tools cleanly
        probed = client.post("/api/assistant/mcp/servers/docs_remote/test")
        assert probed.status_code == 200
        assert probed.json()["ok"] is True and probed.json()["tool_count"] == 1

        # Delete remote server
        deleted = client.delete("/api/assistant/mcp/servers/docs_remote")
        assert deleted.status_code == 200 and deleted.json()["deleted"] is True
        after = client.get("/api/assistant/mcp/servers").json()
        assert all(s["name"] != "docs_remote" for s in after)
    finally:
        _clear_ui_servers()
