"""HTTP interface of the assistant."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from latentflow.assistant import settings
from latentflow.assistant.conversation import approve, carry, clear, send
from latentflow.assistant.conversation.engine import state
from latentflow.assistant.mcp import (
    delete_remote_server,
    list_servers,
    probe_server,
    save_remote_server,
    toggle_server,
)
from latentflow.assistant.providers.catalogue import list_models
from latentflow.assistant.tools import available_tools
from latentflow.assistant.types import AssistantError

router = APIRouter(prefix="/api/assistant", tags=["assistant"])


class Message(BaseModel):
    thread: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1, max_length=40000)
    context: dict[str, Any] = Field(default_factory=dict)


class Approval(BaseModel):
    thread: str = Field(min_length=1, max_length=120)
    decisions: dict[str, bool]
    context: dict[str, Any] = Field(default_factory=dict)


@router.get("/settings")
def get_settings() -> dict[str, Any]:
    return settings.public()


@router.post("/settings")
def set_settings(updates: dict[str, Any]) -> dict[str, Any]:
    try:
        return settings.save(updates)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/models")
async def models(provider: str) -> dict[str, Any]:
    return await list_models(provider)


@router.get("/tools")
async def tools() -> list[dict[str, Any]]:
    found = await available_tools(settings.load())
    return [{"name": t.name, "description": t.description, "action": t.action} for t in found.values()]


@router.get("/thread")
def thread(thread: str) -> dict[str, Any]:
    return state(thread)


@router.delete("/thread")
def forget(thread: str) -> dict[str, Any]:
    clear(thread)
    return state(thread)


class Carry(BaseModel):
    source: str = Field(min_length=1, max_length=120)
    target: str = Field(min_length=1, max_length=120)


@router.post("/carry")
def continue_elsewhere(body: Carry) -> dict[str, Any]:
    carry(body.source, body.target)
    return state(body.target)


@router.post("/message")
async def message(body: Message) -> dict[str, Any]:
    try:
        return await send(body.thread, body.text, body.context)
    except AssistantError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/approve")
async def approval(body: Approval) -> dict[str, Any]:
    try:
        return await approve(body.thread, body.decisions, body.context)
    except AssistantError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class MCPServerIn(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    url: str = Field(min_length=8, max_length=2000)
    auth_token: str = ""
    read_only: bool = True
    enabled: bool = True
    description: str = ""


class MCPToggleIn(BaseModel):
    enabled: bool


@router.get("/mcp/servers")
def list_mcp_servers() -> list[dict[str, Any]]:
    return [srv.to_public_dict() for srv in list_servers(settings.load(), include_disabled=True)]


@router.post("/mcp/servers")
def upsert_mcp_server(body: MCPServerIn) -> dict[str, Any]:
    try:
        srv = save_remote_server(
            body.name,
            body.url,
            auth_token=body.auth_token,
            read_only=body.read_only,
            enabled=body.enabled,
            description=body.description,
        )
        return srv.to_public_dict()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/mcp/servers/{name}/toggle")
def toggle_mcp_server(name: str, body: MCPToggleIn) -> dict[str, Any]:
    try:
        return toggle_server(name, body.enabled)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/mcp/servers/{name}")
def remove_mcp_server(name: str) -> dict[str, Any]:
    try:
        deleted = delete_remote_server(name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"MCP server '{name}' not found.")
    return {"deleted": True, "name": name}


@router.post("/mcp/servers/{name}/test")
async def test_mcp_server(name: str) -> dict[str, Any]:
    try:
        return await probe_server(name, settings.load())
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
