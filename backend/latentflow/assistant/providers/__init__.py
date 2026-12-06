"""The ways of reaching a language model, behind one interface."""

from __future__ import annotations

from typing import Any

from latentflow.ai_loop.integrations import load_raw_config
from latentflow.assistant.providers.anthropic import AnthropicProvider
from latentflow.assistant.providers.base import Provider
from latentflow.assistant.providers.local import LocalProvider
from latentflow.assistant.providers.openai_compatible import OpenAICompatibleProvider
from latentflow.assistant.providers.openai_responses import OpenAIResponsesProvider
from latentflow.assistant.types import AssistantError


def make_provider(settings: dict[str, Any]) -> Provider:
    provider = _make(settings)
    provider.reply_tokens = int(settings.get("reply_tokens", 2048) or 2048)
    provider.context_tokens = int(settings.get("context_tokens", 0) or 0)
    provider.thinking = bool(settings.get("thinking", False))
    return provider


def _make(settings: dict[str, Any]) -> Provider:
    name = settings["provider"]
    model = str(settings.get("model", "")).strip()
    if name == "local":
        return LocalProvider(model, dynamic_vram=str(settings.get("dynamic_vram", "auto") or "auto"))
    if name == "local_transformers":
        return LocalProvider(model or "Qwen/Qwen3.5-9B", backend="transformers",
                             dynamic_vram=str(settings.get("dynamic_vram", "auto") or "auto"))
    config = load_raw_config()[name]
    model = model or str(config.get("default_model", ""))
    key = str(config.get("api_key", "")).strip()
    if name == "anthropic":
        if not key:
            raise AssistantError("Claude needs an API key: add it under Integrations > Anthropic, or choose another provider.")
        return AnthropicProvider(model, key)
    base = str(config.get("base_url", "")).rstrip("/")
    if name == "openai" and not key:
        raise AssistantError("OpenAI needs an API key: add it under Integrations > OpenAI, or choose another provider.")
    if name == "openai":
        # function tools with reasoning models only work on the Responses API
        return OpenAIResponsesProvider(base or "https://api.openai.com/v1", model, key)
    if name == "ollama" and not base.endswith("/v1"):
        base += "/v1"
    return OpenAICompatibleProvider(name, base, model, key)


__all__ = ["Provider", "make_provider"]
