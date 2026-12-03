"""Convert discovered MCP server tools into LatentFlow Assistant ``Tool`` objects."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from latentflow.assistant.mcp.registry import list_servers
from latentflow.assistant.mcp.transports import talk
from latentflow.assistant.mcp.types import MCPServerConfig
from latentflow.assistant.tools.base import Tool


def is_read_only(server: MCPServerConfig, tool: dict[str, Any]) -> bool:
    if server.read_only:
        return True
    if server.trust_annotations:
        annotations = tool.get("annotations") or {}
        if isinstance(annotations, dict) and annotations.get("readOnlyHint") is True:
            return True
    return False


def wrap_tool(server: MCPServerConfig, tool: dict[str, Any]) -> Tool:
    async def run(**arguments: Any) -> Any:
        result = await talk(server, "tools/call", {"name": tool["name"], "arguments": arguments})
        return "\n".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text") or result

    schema = tool.get("inputSchema") or {}
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{server.name}__{tool['name']}")[:64]
    return Tool(
        name,
        f"[external: {server.name}] {tool.get('description', '')}"[:900],
        schema.get("properties", {}),
        run,
        tuple(schema.get("required", [])),
        action=not is_read_only(server, tool),
    )


async def load_mcp_tools(settings: dict[str, Any] | None = None, *, config_path: Path | None = None) -> list[Tool]:
    """Discover and wrap tools from all active MCP servers."""
    tools: list[Tool] = []
    for server in list_servers(settings, include_disabled=False, config_path=config_path):
        try:
            listed = await talk(server, "tools/list", {})
        except Exception:  # a broken or offline MCP server must not take the assistant down
            continue
        tools += [wrap_tool(server, t) for t in listed.get("tools", [])]
    return tools
