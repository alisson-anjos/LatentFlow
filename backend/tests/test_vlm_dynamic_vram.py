"""Tests for DynamicVRAM streaming & training-safe offload in NativeSession and Assistant LocalProvider."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from latentflow.assistant import settings as assistant_settings
from latentflow.assistant.providers.local import LocalProvider
from latentflow.assistant.types import AssistantError
from latentflow.vlm.sessions import attach_dynamic_vram, compute_offload_layers


class _TinyBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.lin = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class _TinyVLM(nn.Module):
    def __init__(self, num_layers: int = 6, dim: int = 16) -> None:
        super().__init__()
        self.visual = nn.Linear(dim, dim)
        self.language_model = nn.Module()
        self.language_model.embed_tokens = nn.Embedding(32, dim)
        self.language_model.layers = nn.ModuleList([_TinyBlock(dim) for _ in range(num_layers)])
        self.language_model.norm = nn.LayerNorm(dim)


def test_compute_offload_layers_modes() -> None:
    model = _TinyVLM(num_layers=6, dim=32)
    assert compute_offload_layers(model, "off", free_bytes=0) == 0
    assert compute_offload_layers(model, "full", free_bytes=10**12) == 6
    # Fits comfortably with headroom -> 0 offloaded
    assert compute_offload_layers(model, "auto", free_bytes=10**12, min_free_bytes=1024) == 0
    # Tight budget -> offloads all or most layers
    layer_size = sum(p.numel() * p.element_size() for p in model.language_model.layers[0].parameters())
    fixed_size = sum(p.numel() * p.element_size() for p in model.visual.parameters()) + \
        sum(p.numel() * p.element_size() for p in model.language_model.embed_tokens.parameters()) + \
        sum(p.numel() * p.element_size() for p in model.language_model.norm.parameters())
    # Room for exactly 2 layers
    free = fixed_size + 2 * layer_size + 1024
    assert compute_offload_layers(model, "auto", free_bytes=free, min_free_bytes=1024) == 4


def test_attach_dynamic_vram_streams_layers_and_visual() -> None:
    model = _TinyVLM(num_layers=4, dim=16)
    swapper = attach_dynamic_vram(model, torch.device("cpu"), offload_layers=2, stream_visual=True)
    assert swapper is not None
    x = torch.randn(1, 16)
    v_out = model.visual(x)
    assert v_out.shape == (1, 16)
    h = x
    for layer in model.language_model.layers:
        h = layer(h)
    assert h.shape == (1, 16)
    swapper.clear_prefetch()


def test_assistant_settings_validates_dynamic_vram(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LATENTFLOW_DB_PATH", str(tmp_path / "test.db"))
    saved = assistant_settings.save({"dynamic_vram": "full"})
    assert saved["dynamic_vram"] == "full"
    with pytest.raises(assistant_settings.AssistantSettingsError, match="dynamic_vram"):
        assistant_settings.save({"dynamic_vram": "invalid_mode"})


def test_local_provider_training_safe_dynamic_vram(monkeypatch) -> None:
    import latentflow.main as main_mod

    monkeypatch.setattr(main_mod, "trainer", SimpleNamespace(status="running"))

    # dynamic_vram="off" still blocks during training
    p_off = LocalProvider("Qwen/Qwen3-VL-4B-Instruct", backend="native", dynamic_vram="off")
    with pytest.raises(AssistantError, match="DynamicVRAM"):
        asyncio.run(p_off.reply("sys", [{"role": "user", "content": "hi"}], []))

    # dynamic_vram="auto" allows replying during active training via full training-safe offload
    called: dict[str, object] = {}

    def fake_generate(self, system, text, pictures, training_active=False):
        called["training_active"] = training_active
        return "Training looks healthy!"

    monkeypatch.setattr(LocalProvider, "_generate", fake_generate)
    p_auto = LocalProvider("Qwen/Qwen3-VL-4B-Instruct", backend="native", dynamic_vram="auto")
    reply = asyncio.run(p_auto.reply("sys", [{"role": "user", "content": "status?"}], []))
    assert called["training_active"] is True
    assert "healthy" in reply.text


def test_qwen4_w4a8_assistant_preset_and_resolver(tmp_path, monkeypatch) -> None:
    from latentflow.assistant.providers import catalogue
    from latentflow.vlm import transformers_backend

    listed = asyncio.run(catalogue.list_models("local_transformers"))
    assert "Qwen4-35B-A3B (W4A8)" in listed["models"]
    assert "Qwen4-35B-A3B (W4A8)" in transformers_backend.SINGLE_FILE_PRESETS

    fake_ckpt = tmp_path / "qwen4_35b_a3b_w4a8_gptq.safetensors"
    fake_ckpt.write_bytes(b"stub")
    fake_folder = tmp_path / ".qwen4_35b_a3b_w4a8_gptq.hf"
    fake_folder.mkdir()

    seen: dict[str, object] = {}

    def fake_download(repo_id: str, filename: str) -> str:
        seen["repo_id"] = repo_id
        seen["filename"] = filename
        return str(fake_ckpt)

    def fake_single_file_folder(path, repo_id=None):
        seen["base_repo"] = repo_id
        return fake_folder

    import huggingface_hub
    from latentflow.engine.model_tools import quantized_weights

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(quantized_weights, "single_file_folder", fake_single_file_folder)

    resolved, is_quant = transformers_backend.resolve_transformers_source("Qwen4-35B-A3B (W4A8)")
    assert is_quant is True
    assert resolved == str(fake_folder)
    assert seen == {
        "repo_id": "Alissonerdx/TE-PK-Minimax-H3",
        "filename": "text_encoders/qwen4_35b_a3b_w4a8_gptq.safetensors",
        "base_repo": "Qwen/Qwen4-35B-A3B",
    }

    # Direct Hugging Face URL also resolves cleanly
    seen.clear()
    url = "https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/blob/main/text_encoders/qwen4_35b_a3b_w4a8_gptq.safetensors"
    resolved2, is_quant2 = transformers_backend.resolve_transformers_source(url)
    assert is_quant2 is True
    assert resolved2 == str(fake_folder)
    assert seen["repo_id"] == "Alissonerdx/TE-PK-Minimax-H3"
    assert seen["filename"] == "text_encoders/qwen4_35b_a3b_w4a8_gptq.safetensors"

