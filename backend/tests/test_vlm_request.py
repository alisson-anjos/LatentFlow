from latentflow.ai_loop.integrations import save_config
from latentflow.engine.vlm_captioner import _resolve_api_key, chat_request


def test_openai_gets_the_fields_new_models_accept() -> None:
    new = chat_request("openai", "gpt-5.4-mini", [])
    assert new["max_completion_tokens"] and "max_tokens" not in new and "temperature" not in new
    local = chat_request("local_ollama", "qwen", [])
    assert local["max_tokens"] == 512 and local["temperature"] == 0.2


def test_the_key_saved_in_integrations_reaches_the_vlm_nodes(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    save_config({"openai": {"api_key": "saved-key"}, "anthropic": {"api_key": "claude-key"}})
    assert _resolve_api_key("openai", "") == "saved-key" and _resolve_api_key("anthropic_claude", "") == "claude-key"
    assert _resolve_api_key("openai", "typed-on-the-node") == "typed-on-the-node"
