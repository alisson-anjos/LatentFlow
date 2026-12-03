"""Tests for attention kernel selection, TF32, and regional torch.compile wiring."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from latentflow.training.attention import apply_kernel_config, compile_transformer_blocks, sdpa_context


def test_sdpa_context_accepts_known_backends_and_rejects_unknown():
    for name in ("auto", "sdpa_math", "sdpa_flash", "sdpa_efficient"):
        with sdpa_context(name):
            q = torch.randn(1, 2, 8, 16)
            out = F.scaled_dot_product_attention(q, q, q)
            assert out.shape == (1, 2, 8, 16)

    with pytest.raises(ValueError, match="Unknown attention backend"):
        sdpa_context("nonexistent_kernel")


def test_sdpa_flash_handles_large_head_dim_like_vae():
    # VAE middle attention uses head_dim=512 (>256 Flash limit); must fall back cleanly.
    q = torch.randn(1, 1, 16, 512)
    with sdpa_context("sdpa_flash"):
        out = F.scaled_dot_product_attention(q, q, q)
    assert out.shape == (1, 1, 16, 512)


def test_external_kernel_fallback_and_strict_mode():
    with sdpa_context("flash_attn_2", fallback_to_sdpa=True):
        pass
    with pytest.raises(RuntimeError, match="not wired"):
        sdpa_context("flash_attn_2", fallback_to_sdpa=False)


def test_regional_compile_and_block_runner_guard(monkeypatch):
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.double_blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])
            self.single_blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

    seen: list[str] = []

    def fake_compile(mod, mode="default"):
        seen.append(mode)
        return mod

    monkeypatch.setattr(torch, "compile", fake_compile)

    m = TinyModel()
    assert compile_transformer_blocks(m, mode="reduce-overhead") == 3
    assert seen == ["reduce-overhead", "reduce-overhead", "reduce-overhead"]

    # When block_runner (block swap / block parallel) is active, torch.compile is skipped.
    m.block_runner = lambda *a, **k: None
    notes = apply_kernel_config(
        m,
        {"enable_torch_compile": True, "attention_backend": "sdpa_flash", "fallback_to_sdpa": True},
        torch.device("cpu"),
    )
    assert any("attention=sdpa_flash" in n for n in notes)
    assert any("torch.compile skipped" in n for n in notes)
