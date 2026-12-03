"""Modular MCP client package for the LatentFlow Assistant (built-in HF MCP, SQLite remote HTTP servers, and disk stdio/HTTP)."""

from latentflow.assistant.mcp.types import MCPServerConfig, validate_http_url, validate_server_name
from latentflow.assistant.mcp.transports import clear_cache, talk
from latentflow.assistant.mcp.registry import (
    config_file,
    delete_remote_server,
    hf_mcp_server,
    list_servers,
    probe_server,
    save_remote_server,
    toggle_server,
)
from latentflow.assistant.mcp.adapter import is_read_only, load_mcp_tools, wrap_tool

__all__ = [
    "MCPServerConfig",
    "clear_cache",
    "config_file",
    "delete_remote_server",
    "hf_mcp_server",
    "is_read_only",
    "list_servers",
    "load_mcp_tools",
    "probe_server",
    "save_remote_server",
    "talk",
    "toggle_server",
    "validate_http_url",
    "validate_server_name",
    "wrap_tool",
]
