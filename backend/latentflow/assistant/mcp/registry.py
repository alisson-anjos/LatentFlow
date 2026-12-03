"""MCP server registry: built-in Hugging Face MCP, SQLite remote HTTP servers, and disk config."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from latentflow.assistant import settings as assistant_settings
from latentflow.assistant.mcp.transports import clear_cache, talk
from latentflow.assistant.mcp.types import MCPServerConfig, validate_http_url, validate_server_name
from latentflow.core.database import db_get_config, db_set_config, init_db

_DB_KEY = "assistant_mcp_servers"
_HF_MCP_URL = "https://huggingface.co/mcp"
_BUILTIN_NAMES = {"huggingface"}


def config_file() -> Path:
    from latentflow.main import WORKSPACE_DIR

    return WORKSPACE_DIR / "assistant_mcp.json"


def _hf_token() -> str:
    try:
        from latentflow.ai_loop.integrations import load_raw_config

        cfg = load_raw_config()
        token = str((cfg.get("huggingface") or {}).get("api_key", "") or "").strip()
        if token:
            return token
    except Exception:
        pass
    return str(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()


def hf_mcp_server(settings: dict[str, Any] | None, *, include_disabled: bool = False) -> MCPServerConfig | None:
    """Built-in Hugging Face MCP configuration (enabled by default when ``settings`` is provided)."""
    if settings is None:
        return None
    enabled = bool(settings.get("hf_mcp", True))
    if not enabled and not include_disabled:
        return None
    token = _hf_token()
    return MCPServerConfig(
        name="huggingface",
        transport="http",
        url=_HF_MCP_URL,
        headers={"Authorization": f"Bearer {token}"} if token else {},
        enabled=enabled,
        read_only=False,
        trust_annotations=True,
        source="builtin",
        description="Official Hugging Face MCP (datasets, models, repos, docs & Spaces)",
        list_timeout=8.0,
    )


def load_ui_servers() -> list[MCPServerConfig]:
    init_db()
    saved = db_get_config(_DB_KEY)
    if not isinstance(saved, list):
        return []
    servers: list[MCPServerConfig] = []
    for item in saved:
        if isinstance(item, dict) and item.get("name") and item.get("url"):
            servers.append(MCPServerConfig.from_raw(item, source="ui"))
    return servers


def _save_ui_servers(servers: list[MCPServerConfig]) -> None:
    init_db()
    db_set_config(_DB_KEY, [s.to_storage_dict() for s in servers])
    clear_cache()


def load_file_servers(path: Path | None = None) -> list[MCPServerConfig]:
    target = config_file() if path is None else path
    if not target.is_file():
        return []
    raw_list = json.loads(target.read_text(encoding="utf-8")).get("servers", [])
    return [MCPServerConfig.from_raw(item, source="file") for item in raw_list if isinstance(item, dict) and item.get("name")]


def list_servers(
    settings: dict[str, Any] | None = None,
    *,
    include_disabled: bool = False,
    config_path: Path | None = None,
) -> list[MCPServerConfig]:
    """Collect active (or all) configured MCP servers, deduplicated by name."""
    by_name: dict[str, MCPServerConfig] = {}

    for srv in load_file_servers(config_path):
        by_name[srv.name] = srv

    if settings is not None:
        for srv in load_ui_servers():
            by_name.setdefault(srv.name, srv)
        hf = hf_mcp_server(settings, include_disabled=include_disabled)
        if hf is not None:
            by_name.setdefault(hf.name, hf)

    ordered: list[MCPServerConfig] = []
    if "huggingface" in by_name:
        ordered.append(by_name.pop("huggingface"))
    ordered.extend(by_name.values())
    return ordered if include_disabled else [s for s in ordered if s.enabled]


def save_remote_server(
    name: str,
    url: str,
    *,
    auth_token: str = "",
    read_only: bool = True,
    enabled: bool = True,
    description: str = "",
) -> MCPServerConfig:
    """Create or update a remote HTTP MCP server managed from the UI (never allows local commands)."""
    clean_name = validate_server_name(name)
    if clean_name in _BUILTIN_NAMES:
        raise ValueError(f"'{clean_name}' is a reserved built-in MCP server name.")
    clean_url = validate_http_url(url)

    existing = load_ui_servers()
    previous = next((s for s in existing if s.name == clean_name), None)
    clean_token = str(auth_token or "").strip()
    if clean_token:
        headers = {"Authorization": f"Bearer {clean_token}"}
    elif previous is not None:
        headers = dict(previous.headers)
    else:
        headers = {}

    entry = MCPServerConfig(
        name=clean_name,
        transport="http",
        url=clean_url,
        headers=headers,
        enabled=bool(enabled),
        read_only=bool(read_only),
        trust_annotations=True,
        source="ui",
        description=str(description or "").strip(),
    )
    updated = [s for s in existing if s.name != clean_name] + [entry]
    _save_ui_servers(updated)
    return entry


def delete_remote_server(name: str) -> bool:
    clean_name = validate_server_name(name)
    if clean_name in _BUILTIN_NAMES:
        raise ValueError(f"Built-in server '{clean_name}' cannot be deleted (toggle it off instead).")
    existing = load_ui_servers()
    remaining = [s for s in existing if s.name != clean_name]
    if len(remaining) == len(existing):
        return False
    _save_ui_servers(remaining)
    return True


def toggle_server(name: str, enabled: bool) -> dict[str, Any]:
    clean_name = validate_server_name(name)
    if clean_name == "huggingface":
        updated = assistant_settings.save({"hf_mcp": bool(enabled)})
        clear_cache()
        return {"name": "huggingface", "enabled": bool(updated["hf_mcp"])}

    existing = load_ui_servers()
    for srv in existing:
        if srv.name == clean_name:
            srv.enabled = bool(enabled)
            _save_ui_servers(existing)
            return srv.to_public_dict()
    raise ValueError(f"UI-managed MCP server '{clean_name}' was not found.")


async def probe_server(name: str, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Connect to ``name`` and return its live advertised tools."""
    servers = list_servers(settings, include_disabled=True)
    target = next((s for s in servers if s.name == name), None)
    if target is None:
        raise ValueError(f"MCP server '{name}' is not configured.")
    try:
        listed = await talk(target, "tools/list", {}, bypass_cache=True)
    except Exception as exc:
        return {"ok": False, "name": name, "tool_count": 0, "tools": [], "error": str(exc)}

    raw_tools = listed.get("tools", [])
    summaries = [
        {
            "name": str(t.get("name", "")),
            "read_only": bool(target.read_only or (target.trust_annotations and (t.get("annotations") or {}).get("readOnlyHint"))),
            "description": str(t.get("description", ""))[:180],
        }
        for t in raw_tools
    ]
    return {"ok": True, "name": name, "tool_count": len(summaries), "tools": summaries}
