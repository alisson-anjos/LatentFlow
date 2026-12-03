"""Claude through the Messages API."""

from __future__ import annotations

from typing import Any

from latentflow.assistant.providers.base import Provider, post
from latentflow.assistant.types import Reply, ToolCall, ToolSpec

URL = "https://api.anthropic.com/v1/messages"


def to_wire(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tool results travel inside a user turn; consecutive entries of one role are merged."""
    wire: list[dict[str, Any]] = []

    def add(role: str, blocks: list[dict[str, Any]]) -> None:
        if wire and wire[-1]["role"] == role:
            wire[-1]["content"].extend(blocks)
        else:
            wire.append({"role": role, "content": blocks})

    for message in messages:
        if message["role"] == "tool":
            pictures = [{"type": "image", "source": {"type": "base64", "media_type": url[5:url.index(";")], "data": url.split(",", 1)[1]}}
                        for url in message.get("images") or []]
            content = [{"type": "text", "text": message["content"]}, *pictures] if pictures else message["content"]
            add("user", [{"type": "tool_result", "tool_use_id": message["call_id"], "content": content}])
            continue
        blocks = [{"type": "text", "text": message["content"]}] if message.get("content") else []
        blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]} for c in message.get("calls") or []]
        if blocks:
            add(message["role"], blocks)
    return wire


class AnthropicProvider(Provider):
    def __init__(self, model: str, key: str) -> None:
        self.model, self.key = model, key

    async def reply(self, system: str, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> Reply:
        payload = {"model": self.model, "max_tokens": self.reply_tokens, "system": system, "messages": to_wire(messages),
                   "tools": [{"name": t.name, "description": t.description, "input_schema": t.schema} for t in tools]}
        data = await post(URL, payload, {"x-api-key": self.key, "anthropic-version": "2023-06-01"}, f"Claude ({self.model})")
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        calls = [ToolCall(b["id"], b["name"], b.get("input") or {}) for b in data.get("content", []) if b.get("type") == "tool_use"]
        return Reply(text, calls)
