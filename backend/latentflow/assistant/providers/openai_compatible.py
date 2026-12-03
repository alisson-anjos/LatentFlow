"""OpenAI and the servers that speak its chat API: Ollama, LM Studio, vLLM."""

from __future__ import annotations

import json
import uuid
from typing import Any

from latentflow.assistant.providers.base import Provider, arguments, post
from latentflow.assistant.types import Reply, ToolCall, ToolSpec


def to_wire(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = [{"role": "system", "content": system}]
    seen: list[dict[str, Any]] = []  # pictures of tool results: this API takes them only in a user turn after the results

    def show() -> None:
        if seen:
            wire.append({"role": "user", "content": [{"type": "text", "text": "(pictures returned by the tools above)"}, *seen]})
            seen.clear()

    for message in messages:
        if message["role"] != "tool":
            show()
        if message["role"] == "tool":
            wire.append({"role": "tool", "tool_call_id": message["call_id"], "content": message["content"]})
            seen += [{"type": "image_url", "image_url": {"url": url}} for url in message.get("images") or []]
        elif message["role"] == "assistant" and message.get("calls"):
            wire.append({"role": "assistant", "content": message.get("content") or None, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                for c in message["calls"]]})
        else:
            wire.append({"role": message["role"], "content": message.get("content", "")})
    show()
    return wire


class OpenAICompatibleProvider(Provider):
    def __init__(self, name: str, base_url: str, model: str, key: str) -> None:
        self.name, self.base_url, self.model, self.key = name, base_url, model, key

    async def reply(self, system: str, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> Reply:
        payload: dict[str, Any] = {"model": self.model, "messages": to_wire(system, messages)}
        # OpenAI's newer models only take max_completion_tokens; Ollama, LM Studio and vLLM read max_tokens
        payload["max_completion_tokens" if self.name == "openai" else "max_tokens"] = self.reply_tokens
        if tools:
            payload["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.schema}}
                                for t in tools]
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        data = await post(f"{self.base_url}/chat/completions", payload, headers, f"{self.name} ({self.model})")
        message = data["choices"][0]["message"]
        calls = [ToolCall(c.get("id") or uuid.uuid4().hex[:12], c["function"]["name"], arguments(c["function"].get("arguments")))
                 for c in message.get("tool_calls") or []]
        return Reply(message.get("content") or "", calls)
