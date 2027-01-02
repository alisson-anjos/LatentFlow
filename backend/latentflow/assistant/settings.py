"""What the person chose for the assistant. Provider keys and addresses come from the Integrations window."""

from __future__ import annotations

from typing import Any

from latentflow.core.database import db_get_config, db_set_config, init_db

PROVIDERS = ("ollama", "lmstudio", "openai", "anthropic", "local", "local_transformers")
SEARCH_ENGINES = ("none", "searxng", "brave", "tavily", "google", "keenable")
SCOPES = ("tab", "global")
#: which actions run without asking: none, only changes on the canvas, or every one
APPROVAL = ("ask", "canvas", "all")
DYNAMIC_VRAM_MODES = ("off", "auto", "full")
_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "provider": "local_transformers",
    "model": "",  # empty: the default model of the provider
    "history_scope": "tab",
    "approval": "ask",
    "vision": False,  # let the model look at dataset pictures and samples: they are sent to the provider
    "research": False,  # paper, model, code and web search: queries leave this machine
    "hf_mcp": True,  # built-in remote Hugging Face MCP (https://huggingface.co/mcp) using Integrations HF token
    "search_engine": "none",
    "search_url": "",  # SearXNG address
    "search_key": "",
    "search_cx": "",  # Google programmable search engine id
    #: context window of the model in tokens (0: send the usual recent history); older messages are dropped to fit
    "context_tokens": 0,
    #: longest reply the model may write, in tokens
    "reply_tokens": 2048,
    #: local transformers models think before answering (Qwen3.5 and similar): slower, fewer tool mistakes
    "thinking": False,
    #: DynamicVRAM for native PyTorch local assistant: auto (offload excess layers), full (0 MB idle, training-safe), off
    "dynamic_vram": "auto",
}


def load() -> dict[str, Any]:
    init_db()
    saved = db_get_config("assistant")
    return {**_DEFAULTS, **(saved if isinstance(saved, dict) else {})}


def public() -> dict[str, Any]:
    data = load()
    data["has_search_key"] = bool(data.pop("search_key"))
    return data


def save(updates: dict[str, Any]) -> dict[str, Any]:
    data = load()
    for key, value in updates.items():
        if key not in _DEFAULTS or (key == "search_key" and not str(value).strip()):
            continue
        data[key] = type(_DEFAULTS[key])(value)
    for key, allowed in (("provider", PROVIDERS), ("search_engine", SEARCH_ENGINES), ("history_scope", SCOPES),
                         ("approval", APPROVAL), ("dynamic_vram", DYNAMIC_VRAM_MODES)):
        if data[key] not in allowed:
            raise AssistantSettingsError(f"{key} must be one of: {', '.join(allowed)}.")
    if data["context_tokens"] and data["context_tokens"] < 2048:
        raise AssistantSettingsError("context_tokens must be 0 (automatic) or at least 2048.")
    if not 128 <= data["reply_tokens"] <= 32768:
        raise AssistantSettingsError("reply_tokens must be between 128 and 32768.")
    db_set_config("assistant", data)
    return public()


class AssistantSettingsError(ValueError):
    pass
