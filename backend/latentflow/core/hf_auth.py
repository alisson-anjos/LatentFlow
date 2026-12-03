"""The Hugging Face token every download uses.

Order: the token saved in Settings > Integrations, then HF_TOKEN, then ``huggingface-cli login``.
"""

from __future__ import annotations


def hf_token() -> str | None:
    """None lets huggingface_hub apply its own defaults (the cached CLI login)."""
    from latentflow.ai_loop.integrations import load_raw_config

    return str(load_raw_config().get("huggingface", {}).get("api_key") or "").strip() or None
