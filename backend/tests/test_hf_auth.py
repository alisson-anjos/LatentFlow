from __future__ import annotations

from latentflow.ai_loop import integrations
from latentflow.core.hf_auth import hf_token
from latentflow.models.common import downloads


def test_saved_token_reaches_the_download(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(integrations, "load_raw_config", lambda: {"huggingface": {"api_key": " hf_saved "}})
    seen = {}
    monkeypatch.setattr(downloads, "ensure_space", lambda *a: None)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo, name, **kw: seen.update(kw) or str(tmp_path))
    assert hf_token() == "hf_saved"
    downloads.fetch_file("org/repo", "file.safetensors")
    assert seen["token"] == "hf_saved"


def test_without_a_saved_token_the_hub_defaults_apply(monkeypatch) -> None:
    monkeypatch.setattr(integrations, "load_raw_config", lambda: {"huggingface": {"api_key": ""}})
    assert hf_token() is None
