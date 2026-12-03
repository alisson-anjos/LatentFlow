"""MCP JSON-RPC transports: Streamable HTTP (JSON + SSE) and local stdio."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from typing import Any

import httpx

from latentflow.assistant.mcp.types import MCPServerConfig

_TIMEOUT = 60.0
_LIST_CACHE_TTL = 600.0
_LIST_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}


def clear_cache() -> None:
    """Clear cached HTTP MCP ``tools/list`` responses."""
    _LIST_CACHE.clear()


def _as_config(server: MCPServerConfig | dict[str, Any]) -> MCPServerConfig:
    if isinstance(server, MCPServerConfig):
        return server
    return MCPServerConfig.from_raw(server)


def _decode_http_rpc(response: httpx.Response, server_name: str, expected_id: int) -> dict[str, Any]:
    response.raise_for_status()
    content_type = response.headers.get("content-type", "").lower()
    raw_text = response.text
    messages: list[dict[str, Any]] = []
    if "text/event-stream" in content_type or raw_text.lstrip().startswith("data:"):
        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            payload = stripped[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                messages.append(parsed)
    else:
        parsed = response.json()
        if isinstance(parsed, dict):
            messages.append(parsed)
        elif isinstance(parsed, list):
            messages.extend(item for item in parsed if isinstance(item, dict))

    for message in messages:
        if message.get("id") == expected_id:
            if "error" in message:
                err = message["error"]
                detail = err.get("message") if isinstance(err, dict) else str(err)
                raise RuntimeError(f"MCP server '{server_name}': {detail}")
            return message["result"]
    raise RuntimeError(f"MCP server '{server_name}' returned no JSON-RPC response for id={expected_id}.")


def _cache_key(server: MCPServerConfig) -> tuple[str, str]:
    headers = {str(k).lower(): str(v) for k, v in server.headers.items()}
    digest = hashlib.sha256(json.dumps(headers, sort_keys=True).encode("utf-8")).hexdigest()
    return server.url, digest


async def talk_http(
    server: MCPServerConfig | dict[str, Any],
    method: str,
    params: dict[str, Any],
    *,
    bypass_cache: bool = False,
) -> dict[str, Any]:
    """Perform a single-turn MCP Streamable HTTP handshake and RPC call."""
    cfg = _as_config(server)
    timeout = float(cfg.list_timeout if method == "tools/list" else _TIMEOUT)
    if method == "tools/list" and not bypass_cache:
        key = _cache_key(cfg)
        cached = _LIST_CACHE.get(key)
        if cached and (time.monotonic() - cached[0]) < _LIST_CACHE_TTL:
            return cached[1]

    base_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        **{str(k): str(v) for k, v in cfg.headers.items()},
    }
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        init_resp = await client.post(
            cfg.url,
            headers=base_headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "latentflow", "version": "1.0"},
                },
            },
        )
        _decode_http_rpc(init_resp, cfg.name, 1)
        sid = init_resp.headers.get("mcp-session-id") or init_resp.headers.get("Mcp-Session-Id")
        req_headers = {**base_headers, **({"Mcp-Session-Id": sid} if sid else {})}
        try:
            await client.post(cfg.url, headers=req_headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        except Exception:
            pass
        rpc_resp = await client.post(
            cfg.url,
            headers=req_headers,
            json={"jsonrpc": "2.0", "id": 2, "method": method, "params": params},
        )
        result = _decode_http_rpc(rpc_resp, cfg.name, 2)

    if method == "tools/list":
        _LIST_CACHE[_cache_key(cfg)] = (time.monotonic(), result)
    return result


async def talk_stdio(
    server: MCPServerConfig | dict[str, Any],
    method: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Start a local stdio MCP server, run one RPC call, and stop it."""
    cfg = _as_config(server)
    process = await asyncio.create_subprocess_exec(
        *cfg.command,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env={**os.environ, **cfg.env},
        limit=8 * 1024 * 1024,
    )

    async def send(message: dict[str, Any]) -> None:
        process.stdin.write((json.dumps({"jsonrpc": "2.0", **message}) + "\n").encode())
        await process.stdin.drain()

    async def answer(identifier: int) -> dict[str, Any]:
        while True:
            line = await process.stdout.readline()
            if not line:
                raise RuntimeError(f"MCP server '{cfg.name}' closed without answering.")
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if message.get("id") == identifier:
                if "error" in message:
                    raise RuntimeError(f"MCP server '{cfg.name}': {message['error'].get('message')}")
                return message["result"]

    try:
        async with asyncio.timeout(_TIMEOUT):
            await send(
                {
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "latentflow", "version": "1.0"}},
                }
            )
            await answer(1)
            await send({"method": "notifications/initialized"})
            await send({"id": 2, "method": method, "params": params})
            return await answer(2)
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()


async def talk(
    server: MCPServerConfig | dict[str, Any],
    method: str,
    params: dict[str, Any],
    *,
    bypass_cache: bool = False,
) -> dict[str, Any]:
    """Send a JSON-RPC request to a Streamable HTTP or stdio MCP server."""
    cfg = _as_config(server)
    if cfg.transport == "http":
        return await talk_http(cfg, method, params, bypass_cache=bypass_cache)
    return await talk_stdio(cfg, method, params)
