"""Unit tests for pure-PyTorch Ideogram 4 (zero diffusers) and DynamicVRAM async BlockSwapper / stream_module."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import torch
from torch import nn

from latentflow.core.arch_specs import DIT_SPECS, TEXT_ENCODER_SPECS, VAE_SPECS
from latentflow.core.model_file_map import SLOTS
from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.lora import inject_lora
from latentflow.models.ideogram4 import sampling
from latentflow.models.ideogram4.transformer import (
    Ideogram4_6Config,
    Ideogram4_6Transformer2DModel,
    Ideogram4Config,
    Ideogram4Transformer2DModel,
)
from latentflow.models.ideogram4.weights import fold_fp8_weight_scales
from latentflow.models.plugin_registry import find_model_plugin
from latentflow.training.backends import FAMILIES
from latentflow.training.memory import BlockSwapper, stream_module


def test_ideogram4_zero_diffusers_imports():
    pkg_dir = Path(__file__).resolve().parents[1] / "latentflow" / "models" / "ideogram4"
    backend_file = Path(__file__).resolve().parents[1] / "latentflow" / "training" / "backends" / "ideogram4.py"
    for py_file in [*pkg_dir.glob("*.py"), backend_file]:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith("diffusers") for a in node.names), f"diffusers imported in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("diffusers"), f"diffusers imported in {py_file}"


def test_ideogram4_forward_backward_lora_and_velocity():
    cfg = Ideogram4Config(
        emb_dim=64,
        num_layers=2,
        num_heads=2,
        intermediate_size=128,
        adanln_dim=32,
        in_channels=128,
        llm_features_dim=48,
        mrope_section=(6, 5, 5),
    )
    model = Ideogram4Transformer2DModel(cfg)
    params = inject_lora(
        model,
        ["qkv", "o", "w1"],
        rank=4,
        alpha=4.0,
        adapter=AdapterSpec("LoRA"),
        device=torch.device("cpu"),
    )
    assert len(params) > 0

    latents = torch.randn(1, 128, 2, 2)
    t = torch.tensor([0.5])
    llm = torch.randn(1, 5, 48)
    mask = torch.ones(1, 5, dtype=torch.long)
    vel = sampling.predict_velocity(model, latents, t, llm, mask)
    assert vel.shape == latents.shape
    assert torch.isfinite(vel).all()
    vel.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)


def test_ideogram4_patchify_sigmas_and_fp8_fold():
    z = torch.randn(1, 32, 4, 4)
    p = sampling.patchify_latents(z, patch_size=2)
    assert p.shape == (1, 128, 2, 2)
    assert torch.equal(sampling.unpatchify_latents(p, patch_size=2), z)

    sigmas = sampling.get_ideogram4_sigmas(8, 1024, 1024)
    assert sigmas.shape == (9,)
    assert sigmas[0] > sigmas[-2] > sigmas[-1] == 0.0

    w_fp8 = torch.ones((4, 8), dtype=torch.float8_e4m3fn)
    sc = torch.tensor([2.0, 4.0, 0.5, 1.0], dtype=torch.float32)
    folded = fold_fp8_weight_scales({"a.weight": w_fp8, "a.weight_scale": sc})
    assert "a.weight_scale" not in folded
    assert folded["a.weight"].dtype == torch.bfloat16
    assert torch.allclose(folded["a.weight"].float(), sc[:, None].expand(4, 8), atol=1e-2)


def test_ideogram4_registered_in_specs_plugins_slots_and_template():
    assert "Ideogram-4" in FAMILIES
    assert "Ideogram-4" in DIT_SPECS
    spec = DIT_SPECS["Ideogram-4"]
    assert spec["recommended_vae"] in VAE_SPECS
    assert spec["recommended_text_encoder"] in TEXT_ENCODER_SPECS
    plugin = find_model_plugin("Ideogram-4")
    assert plugin is not None and plugin.training_ready is True

    slots = [s for s in SLOTS if s.family == "Ideogram-4"]
    assert len(slots) >= 2

    tpl_path = Path(__file__).resolve().parents[2] / "templates" / "35_ideogram4_lora.json"
    tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
    assert tpl["family"] == "Ideogram-4"
    assert any(n["type"] == "dit_model" and n["params"]["architecture"] == "Ideogram-4" for n in tpl["nodes"])


def test_dynamic_vram_block_swapper_and_stream_module():
    blocks = [nn.Linear(8, 8) for _ in range(3)]
    for b in blocks:
        b.requires_grad_(False)
    swapper = BlockSwapper(blocks, torch.device("cpu"), pinned=False, async_prefetch=True)
    x = torch.randn(2, 8)
    h = x
    for b in blocks:
        h = swapper.run(b, h)
    expected = blocks[2](blocks[1](blocks[0](x)))
    assert torch.allclose(h, expected)

    mod = nn.Linear(8, 8)
    with stream_module(mod, torch.device("cpu")) as m:
        out = m(x)
    assert out.shape == (2, 8)


def test_ideogram4_6_t2i_and_multiref_edit_forward_backward_lora():
    cfg = Ideogram4_6Config(
        emb_dim=64,
        num_layers=2,
        num_heads=2,
        intermediate_size=128,
        adanln_dim=32,
        in_channels=128,
        ref_in_channels=512,
        llm_features_dim=48,
        mrope_section=(6, 5, 5),
    )
    model = Ideogram4_6Transformer2DModel(cfg)
    params = inject_lora(
        model,
        ["qkv", "o", "w1"],
        rank=4,
        alpha=4.0,
        adapter=AdapterSpec("LoRA"),
        device=torch.device("cpu"),
    )
    assert len(params) > 0

    latents = torch.randn(1, 128, 4, 4)
    t = torch.tensor([0.5])
    llm = torch.randn(1, 5, 48)
    mask = torch.ones(1, 5, dtype=torch.long)

    # 1. Text-to-image (no references)
    vel_t2i = sampling.predict_velocity_4_6(model, latents, t, llm, mask, references=None)
    assert vel_t2i.shape == latents.shape
    assert torch.isfinite(vel_t2i).all()

    # 2. Multi-reference image editing (2 references, including odd grid padding test)
    ref1 = torch.randn(1, 128, 4, 4)
    ref2 = torch.randn(1, 128, 3, 3)
    vel_edit = sampling.predict_velocity_4_6(model, latents, t, llm, mask, references=[ref1, ref2])
    assert vel_edit.shape == latents.shape
    assert torch.isfinite(vel_edit).all()
    assert not torch.allclose(vel_t2i, vel_edit)

    vel_edit.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)

    # 3. Ideogram 4.6 resolution-aware schedule
    sigmas = sampling.get_ideogram4_6_sigmas(10, 1024, 1024)
    assert sigmas.shape == (11,)
    assert sigmas[0] > sigmas[-2] > sigmas[-1] == 0.0


def test_ideogram4_6_registered_in_specs_plugins_slots_and_template():
    assert "Ideogram-4.6" in FAMILIES
    assert "Ideogram-4.6" in DIT_SPECS
    spec = DIT_SPECS["Ideogram-4.6"]
    assert spec["max_control_images"] == 8
    assert spec["supports_control_latent_only"] is True
    assert spec["recommended_vae"] in VAE_SPECS
    assert spec["recommended_text_encoder"] in TEXT_ENCODER_SPECS
    assert "Ideogram-4.6" in VAE_SPECS[spec["recommended_vae"]]["compatible_with"]
    assert "Ideogram-4.6" in TEXT_ENCODER_SPECS[spec["recommended_text_encoder"]]["compatible_with"]

    plugin = find_model_plugin("Ideogram-4.6")
    assert plugin is not None and plugin.training_ready is True
    assert plugin.default_hf_repo == "ideogram-ai/Ideogram-4.6-dev-Comfy"

    slots = [s for s in SLOTS if s.family == "Ideogram-4.6"]
    assert len(slots) >= 1

    for tpl_name in ("41_ideogram4_6_edit_lora.json", "42_ideogram4_6_t2i_lora.json"):
        tpl_path = Path(__file__).resolve().parents[2] / "templates" / tpl_name
        tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
        assert tpl["family"] == "Ideogram-4.6"
        assert any(n["type"] == "dit_model" and n["params"]["architecture"] == "Ideogram-4.6" for n in tpl["nodes"])
        assert any(
            n["type"] == "lora_adapter"
            and n["params"].get("distillation_adapter_path")
            == "ostris/ideogram_4_training_adapter/ideogram46_training_adapter_v1.safetensors"
            for n in tpl["nodes"]
        )


def test_ideogram4_6_ostris_training_adapter_hooks(tmp_path: Path) -> None:
    """Verify Assistant attaches to Ostris ideogram46_training_adapter_v1 key layout and toggles off cleanly."""
    from safetensors.torch import save_file

    from latentflow.models.common.assistant import Assistant
    from latentflow.models.ideogram4.transformer import Ideogram4_6Config, Ideogram4_6Transformer2DModel
    from latentflow.training.backends.ideogram4 import Ideogram4_6Backend

    assert (
        Ideogram4_6Backend.default_assistant
        == "ostris/ideogram_4_training_adapter/ideogram46_training_adapter_v1.safetensors"
    )

    cfg = Ideogram4_6Config(
        emb_dim=64,
        num_layers=2,
        num_heads=2,
        intermediate_size=128,
        adanln_dim=32,
        in_channels=128,
        ref_in_channels=512,
        llm_features_dim=48,
        mrope_section=(6, 5, 5),
    )
    model = Ideogram4_6Transformer2DModel(cfg)
    rank = 4
    state = {}
    for i in range(cfg.num_layers):
        for suffix, mod in (
            ("adaln_modulation", model.layers[i].adaln_modulation),
            ("attention.o", model.layers[i].attention.o),
            ("attention.qkv", model.layers[i].attention.qkv),
            ("feed_forward.w1", model.layers[i].feed_forward.w1),
            ("feed_forward.w2", model.layers[i].feed_forward.w2),
            ("feed_forward.w3", model.layers[i].feed_forward.w3),
        ):
            stem = f"diffusion_model.layers.{i}.{suffix}"
            state[f"{stem}.lora_A.weight"] = torch.ones((rank, mod.in_features), dtype=torch.bfloat16) * 0.1
            state[f"{stem}.lora_B.weight"] = torch.ones((mod.out_features, rank), dtype=torch.bfloat16) * 0.1
    adapter_path = tmp_path / "ideogram46_training_adapter_v1.safetensors"
    save_file(state, str(adapter_path))

    assistant = Assistant(model, adapter_path, torch.device("cpu"), weight=1.0)
    assert assistant.layers == cfg.num_layers * 6

    x = torch.randn(1, 4, cfg.emb_dim)
    out_on = model.layers[0].attention.o(x)
    with assistant.off():
        out_off = model.layers[0].attention.o(x)
    assert not torch.allclose(out_on, out_off)
