"""A Qwen3-VL checkpoint inside this process. It has no tool API, so tools are asked for in fenced blocks."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from typing import Any

from latentflow.assistant.providers.base import Provider, arguments
from latentflow.assistant.types import AssistantError, Reply, ToolCall, ToolSpec

DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
_BLOCK = re.compile(r"```tool\s*(\{.*?\})\s*```", re.DOTALL)

PROTOCOL = """## Using tools
To use a tool, answer with one or more blocks exactly like this and nothing after them:
```tool
{"name": "tool_name", "arguments": {}}
```
The results come back to you. When you need no tool, answer the person normally.

Available tools:
"""


#: where a model that keeps writing starts inventing the next turns
_RUNAWAY = re.compile(r"(<\|im_start\|>|<\|im_end\|>|\n\s*(user|assistant|PERSON:|RESULT of )\b|\n\s*<think>)", re.IGNORECASE)


def own_turn(text: str) -> str:
    """The model's own reply: up to its first tool block, without invented turns or results after it."""
    # the model's reasoning (thinking mode) is not part of the reply; an unfinished one means nothing was answered
    text = re.sub(r"^\s*<think>.*?</think>", "", text, count=1, flags=re.DOTALL)
    if text.lstrip().startswith("<think>"):
        text = ""
    closing = text.find("</think>")
    if closing >= 0 and "<think>" not in text[:closing]:  # the chat template opened the reasoning block itself
        text = text[closing + len("</think>"):]
    first = _BLOCK.search(text)
    if first:
        following = list(_BLOCK.finditer(text, first.start()))
        last = first
        for block in following[1:]:  # several calls written one after the other are kept together
            if text[last.end():block.start()].strip():
                break
            last = block
        text = text[:last.end()]
    runaway = _RUNAWAY.search(text)
    if runaway and (not first or runaway.start() > first.end() or runaway.start() < first.start()):
        text = text[:runaway.start()] if not first or runaway.start() < first.start() else text
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def parse(text: str) -> Reply:
    text = own_turn(text)
    calls = []
    for found in _BLOCK.finditer(text):
        data = arguments(found[1])
        if data.get("name"):
            calls.append(ToolCall(uuid.uuid4().hex[:12], str(data["name"]), arguments(data.get("arguments", {}))))
    return Reply(_BLOCK.sub("", text).strip(), calls)


def transcript(messages: list[dict[str, Any]]) -> str:
    lines = []
    for message in messages:
        if message["role"] == "tool":
            lines.append(f"RESULT of {message['name']}:\n{message['content'][:4000]}")
        elif message["role"] == "assistant":
            asked = "".join(f"\n```tool\n{json.dumps({'name': c['name'], 'arguments': c['args']})}\n```" for c in message.get("calls") or [])
            lines.append(f"YOU: {message.get('content', '')}{asked}")
        else:
            lines.append(f"PERSON: {message['content']}")
    return "\n\n".join(lines) + "\n\nYOU:"


class LocalProvider(Provider):
    def __init__(self, model: str, backend: str = "native", dynamic_vram: str = "auto") -> None:
        self.backend = backend
        self.source = model or DEFAULT_MODEL
        self.dynamic_vram = dynamic_vram
        self.model: Any = None

    async def reply(self, system: str, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> Reply:
        from latentflow.main import trainer

        training_active = trainer.status == "running"
        if training_active and (self.backend != "native" or self.dynamic_vram == "off"):
            raise AssistantError(
                "The local model shares the GPU with the run in progress. Enable DynamicVRAM (auto/full) on the "
                "native Qwen3-VL (PyTorch) assistant to stream layer-by-layer safely during training, wait/stop the "
                "run, or choose Ollama, LM Studio, OpenAI or Claude in the assistant settings."
            )
        listed = "\n".join(f"- {t.name}: {t.description} Arguments: {json.dumps(t.schema.get('properties', {}))}" for t in tools)
        pictures = [url for m in messages for url in m.get("images") or []][-4:]
        return parse(await asyncio.to_thread(
            self._generate, f"{system}\n\n{PROTOCOL}{listed}", transcript(messages), pictures, training_active
        ))

    def _generate(self, system: str, text: str, pictures: list[str], training_active: bool = False) -> str:
        import torch

        from latentflow.vlm.sessions import NativeSession

        desired_vram = "full" if (training_active and self.backend == "native") else self.dynamic_vram
        # If training started while a non-offloaded session was resident on GPU, reload in full training-safe mode
        if (self.model is not None and self.backend == "native"
                and training_active and getattr(self.model, "dynamic_vram", "off") != "full"):
            self.model.close()
            self.model = None
        if self.model is None:
            if self.backend == "transformers":
                from latentflow.vlm.sessions import TransformersSession

                self.model = TransformersSession({"model_name": self.source, "dynamic_vram": desired_vram})
            else:
                precision = "int8" if torch.cuda.is_available() else "bf16"
                self.model = NativeSession({
                    "model_name": self.source,
                    "model_precision": precision,
                    "dynamic_vram": desired_vram,
                })
        from latentflow.assistant.tools.pictures import open_data_url

        images = [open_data_url(u).convert("RGB") for u in pictures]
        if self.backend == "transformers" and self.thinking:
            # the reasoning comes before the answer and is dropped from what the person sees: it needs its own room
            return self.model.model.generate(images, text, system, max_new_tokens=self.reply_tokens + 4096, thinking=True)
        if hasattr(self.model, "generate_safe"):
            return self.model.generate_safe(
                images, text, system, max_new_tokens=self.reply_tokens, training_active=training_active
            )
        return self.model.model.generate(images, text, system, max_new_tokens=self.reply_tokens)

    async def close(self) -> None:
        if self.model is not None:
            self.model.close()
            self.model = None
