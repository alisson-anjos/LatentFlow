"""OpenAI's Responses API: the only OpenAI endpoint that takes function tools together with reasoning.

Reasoning models (gpt-5 and later) answer HTTP 400 on /chat/completions when tools are sent and the model
reasons, so the assistant talks to OpenAI itself through /responses. Servers that only speak the chat API
(Ollama, LM Studio, vLLM) keep using openai_compatible.py.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from latentflow.assistant.providers.base import Provider, arguments, post
from latentflow.assistant.types import AssistantError, Reply, ToolCall, ToolSpec


def to_wire(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The conversation as Responses input items; the system prompt goes in ``instructions``."""
    wire: list[dict[str, Any]] = []
    seen: list[dict[str, Any]] = []  # pictures of tool results: a function output is text, so they follow in a user turn

    def show() -> None:
        if seen:
            wire.append({"role": "user", "content": [{"type": "input_text", "text": "(pictures returned by the tools above)"}, *seen]})
            seen.clear()

    for message in messages:
        role = message["role"]
        if role != "tool":
            show()
        if role == "tool":
            wire.append({"type": "function_call_output", "call_id": message["call_id"], "output": message["content"]})
            seen += [{"type": "input_image", "image_url": url} for url in message.get("images") or []]
        elif role == "assistant":
            if message.get("content"):
                wire.append({"role": "assistant", "content": [{"type": "output_text", "text": message["content"]}]})
            wire += [{"type": "function_call", "call_id": c["id"], "name": c["name"], "arguments": json.dumps(c["args"])}
                     for c in message.get("calls") or []]
        else:
            wire.append({"role": role, "content": [{"type": "input_text", "text": message.get("content", "")}]})
    show()
    return wire


def from_wire(data: dict[str, Any]) -> Reply:
    text: list[str] = []
    calls: list[ToolCall] = []
    for item in data.get("output") or []:
        if item.get("type") == "message":
            text += [part.get("text", "") for part in item.get("content") or [] if part.get("type") == "output_text"]
        elif item.get("type") == "function_call":
            calls.append(ToolCall(item.get("call_id") or uuid.uuid4().hex[:12], item["name"], arguments(item.get("arguments"))))
    return Reply("".join(text), calls)


class OpenAIResponsesProvider(Provider):
    def __init__(self, base_url: str, model: str, key: str) -> None:
        self.name, self.base_url, self.model, self.key = "openai", base_url, model, key

    async def reply(self, system: str, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> Reply:
        payload: dict[str, Any] = {
            "model": self.model,
            "instructions": system,
            "input": to_wire(messages),
            # reasoning models count their reasoning against this limit: leave it room besides the answer
            "max_output_tokens": self.reply_tokens + 4096,
            "store": False,  # the conversation lives in LatentFlow; nothing is kept on OpenAI's side
        }
        if self.thinking:
            payload["reasoning"] = {"effort": "medium"}
        if tools:
            payload["tools"] = [{"type": "function", "name": t.name, "description": t.description, "parameters": t.schema}
                                for t in tools]
        data = await post(f"{self.base_url}/responses", payload, {"Authorization": f"Bearer {self.key}"}, f"openai ({self.model})")
        reply = from_wire(data)
        if not reply.text and not reply.calls and data.get("status") == "incomplete":
            why = (data.get("incomplete_details") or {}).get("reason", "unknown")
            raise AssistantError(f"OpenAI ({self.model}) stopped before answering ({why}). Raise Reply tokens in the assistant settings.")
        return reply
