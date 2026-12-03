"""What every provider does: one reply to a conversation, possibly asking for tools."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

import httpx

from latentflow.assistant.types import AssistantError, Reply, ToolSpec

TIMEOUT = httpx.Timeout(180.0, connect=8.0)


class Provider(ABC):
    #: set from the assistant settings by make_provider
    reply_tokens: int = 2048
    context_tokens: int = 0
    #: local transformers models reason before answering (slower, better at following the tool format)
    thinking: bool = False

    @abstractmethod
    async def reply(self, system: str, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> Reply:
        """``messages``: user / assistant (with ``calls``) / tool (with ``call_id`` and ``name``) entries."""

    async def close(self) -> None:
        pass


async def post(url: str, payload: dict[str, Any], headers: dict[str, str], who: str) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            response = await client.post(url, json=payload, headers=headers)
    except httpx.ConnectError as exc:
        raise AssistantError(f"{who} did not answer at {url}. Start it, or correct its address under Integrations.") from exc
    except httpx.HTTPError as exc:
        raise AssistantError(f"{who}: the request failed ({type(exc).__name__}). Try again or pick another model.") from exc
    if response.status_code >= 400:
        hint = {401: "Check the API key under Integrations.", 403: "Check the API key and the model's access.",
                404: "Check the model name in the assistant settings.", 429: "The service is rate limiting; wait a moment."}
        raise AssistantError(f"{who} answered HTTP {response.status_code}. {hint.get(response.status_code, '')} {response.text[:300]}")
    return response.json()


def arguments(raw: Any) -> dict[str, Any]:
    """Tool arguments as a mapping; what cannot be read is handed to the tool to be reported."""
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, json.JSONDecodeError):
        return {"_unreadable": str(raw)[:500]}
    return value if isinstance(value, dict) else {"_unreadable": str(raw)[:500]}
