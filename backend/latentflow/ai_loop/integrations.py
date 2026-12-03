from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx

from latentflow.core.database import db_get_config, db_set_config, init_db


CONFIG_PATH = Path.home() / ".latentflow" / "integrations.json"

DEFAULT_CONFIG: dict[str, dict[str, Any]] = {
    "openai": {
        "enabled": False,
        "api_key": "",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o",
    },
    "anthropic": {
        "enabled": False,
        "api_key": "",
        "default_model": "claude-3-7-sonnet-latest",
    },
    "ollama": {
        "enabled": True,
        "base_url": "http://127.0.0.1:11434",
        "default_model": "qwen3.5:9b",
    },
    "lmstudio": {
        "enabled": True,
        "base_url": "http://127.0.0.1:1234/v1",
        "default_model": "qwen3.5-9b",
    },
    "runpod": {
        "enabled": False,
        "api_key": "",
        "default_gpu": "NVIDIA GeForce RTX 5090",
        "docker_image": "latentflow/studio:latest",
    },
    "vastai": {
        "enabled": False,
        "api_key": "",
        "default_gpu": "RTX_5090",
    },
    "wandb": {
        "enabled": False,
        "api_key": "",
        "default_project": "latentflow-training",
        "default_entity": "",
    },
    "huggingface": {
        "enabled": True,
        "api_key": "",
        "models_dir": "./workspace/models",
        "cache_dir": "~/.cache/huggingface",
        "auto_download": True,
    },
}


def _mask_secret(val: str) -> str:
    if not val:
        return ""
    if len(val) <= 8:
        return "••••••"
    return f"{val[:4]}••••{val[-4:]}"


def load_raw_config() -> dict[str, dict[str, Any]]:
    cfg = {k: dict(v) for k, v in DEFAULT_CONFIG.items()}
    init_db()
    saved = db_get_config("integrations")
    if saved is None and CONFIG_PATH.exists():
        # One-time migration from legacy ~/.latentflow/integrations.json into SQLite
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                db_set_config("integrations", saved)
        except Exception:
            saved = None

    if isinstance(saved, dict):
        for k, v in saved.items():
            if k in cfg and isinstance(v, dict):
                cfg[k].update(v)

    # Allow env var fallbacks if not set in file
    if not cfg["openai"]["api_key"] and os.getenv("OPENAI_API_KEY"):
        cfg["openai"]["api_key"] = os.environ["OPENAI_API_KEY"]
    if not cfg["anthropic"]["api_key"] and os.getenv("ANTHROPIC_API_KEY"):
        cfg["anthropic"]["api_key"] = os.environ["ANTHROPIC_API_KEY"]
    if not cfg["runpod"]["api_key"] and os.getenv("RUNPOD_API_KEY"):
        cfg["runpod"]["api_key"] = os.environ["RUNPOD_API_KEY"]
    if not cfg["vastai"]["api_key"] and os.getenv("VASTAI_API_KEY"):
        cfg["vastai"]["api_key"] = os.environ["VASTAI_API_KEY"]
    if not cfg["wandb"]["api_key"] and os.getenv("WANDB_API_KEY"):
        cfg["wandb"]["api_key"] = os.environ["WANDB_API_KEY"]
    if not cfg["huggingface"]["api_key"] and (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")):
        cfg["huggingface"]["api_key"] = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or ""
    if os.getenv("LATENTFLOW_MODELS_DIR"):
        cfg["huggingface"]["models_dir"] = os.environ["LATENTFLOW_MODELS_DIR"]

    return cfg


def get_public_config() -> dict[str, dict[str, Any]]:
    raw = load_raw_config()
    out: dict[str, dict[str, Any]] = {}
    for provider, values in raw.items():
        item = dict(values)
        if "api_key" in item:
            item["has_api_key"] = bool(item["api_key"])
            item["api_key_masked"] = _mask_secret(str(item["api_key"]))
            item["api_key"] = ""  # Never send raw secret back to browser
        out[provider] = item
    return out


def save_config(updates: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    current = load_raw_config()
    for provider, patch in updates.items():
        if provider not in current or not isinstance(patch, dict):
            continue
        for k, v in patch.items():
            # Preserve existing secret if UI sent empty api_key
            if k == "api_key" and (v is None or str(v).strip() == ""):
                continue
            if k in ("has_api_key", "api_key_masked"):
                continue
            current[provider][k] = v

    init_db()
    db_set_config("integrations", current)
    return get_public_config()


async def test_integration(provider: str, override: dict[str, Any] | None = None) -> dict[str, Any]:
    """Tests live connectivity against OpenAI, Claude, Ollama, LM Studio, RunPod, or Vast.ai."""
    raw = load_raw_config()
    if provider not in raw:
        return {"ok": False, "message": f"Unknown provider '{provider}'."}

    cfg = dict(raw[provider])
    if override:
        for k, v in override.items():
            if k == "api_key" and not v:
                continue
            cfg[k] = v

    timeout = httpx.Timeout(5.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            if provider == "ollama":
                url = str(cfg.get("base_url", "http://127.0.0.1:11434")).rstrip("/")
                r = await client.get(f"{url}/api/tags")
                r.raise_for_status()
                models = [m.get("name", "") for m in r.json().get("models", [])]
                return {
                    "ok": True,
                    "message": f"Connected to Ollama ({len(models)} local models found).",
                    "models": models,
                }

            if provider == "lmstudio":
                url = str(cfg.get("base_url", "http://127.0.0.1:1234/v1")).rstrip("/")
                r = await client.get(f"{url}/models")
                r.raise_for_status()
                models = [m.get("id", "") for m in r.json().get("data", [])]
                return {
                    "ok": True,
                    "message": f"Connected to LM Studio ({len(models)} loaded models).",
                    "models": models,
                }

            if provider == "openai":
                api_key = str(cfg.get("api_key", "")).strip()
                if not api_key:
                    return {"ok": False, "message": "OpenAI API key is required."}
                url = str(cfg.get("base_url", "https://api.openai.com/v1")).rstrip("/")
                r = await client.get(f"{url}/models", headers={"Authorization": f"Bearer {api_key}"})
                if r.status_code == 200:
                    return {"ok": True, "message": "OpenAI API authenticated successfully."}
                return {"ok": False, "message": f"OpenAI returned HTTP {r.status_code}."}

            if provider == "anthropic":
                api_key = str(cfg.get("api_key", "")).strip()
                if not api_key:
                    return {"ok": False, "message": "Anthropic API key is required."}
                r = await client.get(
                    "https://api.anthropic.com/v1/models",
                    headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                )
                if r.status_code == 200:
                    return {"ok": True, "message": "Anthropic Claude API authenticated successfully."}
                return {"ok": False, "message": f"Anthropic returned HTTP {r.status_code}."}

            if provider == "runpod":
                api_key = str(cfg.get("api_key", "")).strip()
                if not api_key:
                    return {"ok": False, "message": "RunPod API key is required."}
                r = await client.post(
                    "https://api.runpod.io/graphql",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"query": "{ myself { id pods { id name runtime { uptimeInSeconds } } } }"},
                )
                if r.status_code == 200 and "errors" not in r.json():
                    pods = r.json().get("data", {}).get("myself", {}).get("pods", [])
                    return {"ok": True, "message": f"RunPod connected ({len(pods)} active pods)."}
                return {"ok": False, "message": f"RunPod auth failed (HTTP {r.status_code})."}

            if provider == "vastai":
                api_key = str(cfg.get("api_key", "")).strip()
                if not api_key:
                    return {"ok": False, "message": "Vast.ai API key is required."}
                r = await client.get(
                    "https://console.vast.ai/api/v0/users/current/",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                if r.status_code == 200:
                    return {"ok": True, "message": "Vast.ai account authenticated successfully."}
                return {"ok": False, "message": f"Vast.ai returned HTTP {r.status_code}."}

            if provider == "wandb":
                api_key = str(cfg.get("api_key", "")).strip()
                if not api_key:
                    return {"ok": False, "message": "Weights & Biases API key is required."}
                r = await client.post(
                    "https://api.wandb.ai/graphql",
                    auth=("api", api_key),
                    json={"query": "{ viewer { username entity } }"},
                )
                if r.status_code == 200 and r.json().get("data", {}).get("viewer"):
                    user = r.json()["data"]["viewer"].get("username", "authenticated")
                    return {"ok": True, "message": f"Weights & Biases connected as '{user}'!"}
                return {"ok": False, "message": f"W&B authentication failed (HTTP {r.status_code})."}

            if provider == "huggingface":
                api_key = str(cfg.get("api_key", "")).strip()
                if not api_key:
                    return {"ok": False, "message": "Hugging Face token (hf_...) is required for gated/private models."}
                r = await client.get(
                    "https://huggingface.co/api/whoami-v2",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                if r.status_code == 200:
                    name = r.json().get("name", "authenticated")
                    return {"ok": True, "message": f"Hugging Face Hub authenticated as '{name}'!"}
                return {"ok": False, "message": f"Hugging Face auth failed (HTTP {r.status_code})."}

        except httpx.ConnectError:
            return {"ok": False, "message": f"Could not connect to {provider} (service not running or unreachable)."}
        except Exception as exc:
            return {"ok": False, "message": str(exc)}

    return {"ok": False, "message": "Unsupported provider."}
