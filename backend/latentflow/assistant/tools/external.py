"""Backward-compatible facade exposing MCP tools via ``latentflow.assistant.mcp``."""

from __future__ import annotations

from typing import Any

from latentflow.assistant.mcp.registry import config_file, hf_mcp_server
from latentflow.assistant.mcp.transports import clear_cache, talk
from latentflow.assistant.tools.base import Tool


async def external_tools(settings: dict[str, Any] | None = None) -> list[Tool]:
    from latentflow.assistant.mcp.adapter import load_mcp_tools

    # Resolve ``config_file()`` through this module so existing monkeypatches on ``external.config_file`` keep working.
    return await load_mcp_tools(settings, config_path=config_file())


__all__ = ["clear_cache", "config_file", "external_tools", "hf_mcp_server", "talk"]
