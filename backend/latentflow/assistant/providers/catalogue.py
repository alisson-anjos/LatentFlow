"""Which models a provider offers, asked from the provider itself."""

from __future__ import annotations

import re
from typing import Any

import httpx

from latentflow.ai_loop.integrations import load_raw_config

LOCAL = ["Qwen/Qwen3-VL-4B-Instruct", "Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3-VL-2B-Instruct"]
_CHAT = re.compile(r"^(gpt-|o\d|chatgpt)")
_NOT_CHAT = re.compile(r"audio|realtime|live|tts|transcribe|image|embedding|moderation|search|instruct|codex")


def chat_models(ids: list[str]) -> list[str]:
    """OpenAI lists everything it sells; only the conversational ones belong in the list."""
    return sorted((i for i in ids if _CHAT.match(i) and not _NOT_CHAT.search(i)), reverse=True)


async def list_models(provider: str) -> dict[str, Any]:
    """{"models", "default", "error"}; the error says what to do and the person can still type a name."""
    if provider == "local":
        return {"models": LOCAL, "default": LOCAL[0], "error": None}
    if provider == "local_transformers":
        models = ["Qwen/Qwen3.5-9B", "Qwen4-35B-A3B (W4A8)", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-0.8B"]
        return {"models": models, "default": models[0], "error": None}
    config = load_raw_config().get(provider)
    if config is None:
        return {"models": [], "default": "", "error": f"Unknown provider '{provider}'."}
    default, key = str(config.get("default_model", "")), str(config.get("api_key", "")).strip()
    base = str(config.get("base_url", "")).rstrip("/")
    answer = {"models": [], "default": default, "error": None}
    if provider in ("openai", "anthropic") and not key:
        return {**answer, "error": "Add the API key under Integrations to list the models."}
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            if provider == "anthropic":
                response = await client.get("https://api.anthropic.com/v1/models?limit=100",
                                            headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
            elif provider == "ollama":
                response = await client.get(f"{base.removesuffix('/v1')}/api/tags")
            else:
                response = await client.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"} if key else {})
            response.raise_for_status()
            data = response.json()
    except (httpx.HTTPError, ValueError):
        return {**answer, "error": "The provider did not answer. Check that it is running and its address or key under Integrations."}
    if provider == "ollama":
        models = sorted(m.get("name", "") for m in data.get("models", []))
    else:
        models = [m.get("id", "") for m in data.get("data", [])]
        models = chat_models(models) if provider == "openai" else models
    return {**answer, "models": [m for m in models if m and "embed" not in m.lower()]}  # embedding models cannot chat
