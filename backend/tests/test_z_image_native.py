"""Unit tests for the pure-PyTorch Z-Image native model package, registry, and template (zero diffusers)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import torch

from latentflow.core.arch_specs import DIT_SPECS, TEXT_ENCODER_SPECS, VAE_SPECS
from latentflow.core.model_file_map import SLOTS
from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.lora import inject_lora
from latentflow.models.plugin_registry import find_model_plugin
from latentflow.models.z_image import sampling
from latentflow.models.z_image.autoencoder import Flux1AutoEncoder
from latentflow.models.z_image.transformer import ZImageConfig, ZImageTransformer, convert_comfy_state_dict
from latentflow.training.backends import FAMILIES


def test_z_image_zero_diffusers_imports():
    pkg_dir = Path(__file__).resolve().parents[1] / "latentflow" / "models" / "z_image"
    backend_file = Path(__file__).resolve().parents[1] / "latentflow" / "training" / "backends" / "z_image.py"
    for py_file in [*pkg_dir.glob("*.py"), backend_file]:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith("diffusers") for a in node.names), f"diffusers imported in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("diffusers"), f"diffusers imported in {py_file}"


def test_z_image_transformer_forward_backward_and_lora():
    cfg = ZImageConfig(dim=64, ffn_dim=128, n_heads=2, n_layers=2, n_refiner_layers=1, in_channels=16, patch_size=2, cap_feat_dim=32, adaln_dim=32, axes_dims=(8, 12, 12))
    model = ZImageTransformer(cfg)
    params = inject_lora(model, [r"attention\.to_q", r"attention\.to_v", r"feed_forward\.w1"], rank=4, alpha=4.0, adapter=AdapterSpec("LoRA"), device=torch.device("cpu"))
    assert len(params) > 0

    x = torch.randn(1, 16, 4, 4)
    t01 = torch.tensor([0.5])
    cap = torch.randn(1, 6, 32)
    out = model(x, t01, cap)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)


def test_z_image_comfy_key_converter():
    qkv = torch.randn(12, 4)
    sd = {
        "layers.0.attention.qkv.weight": qkv,
        "layers.0.attention.out.weight": torch.randn(4, 4),
        "layers.0.attention.q_norm.weight": torch.ones(2),
        "layers.0.attention.k_norm.weight": torch.ones(2),
        "x_embedder.weight": torch.randn(4, 8),
        "final_layer.linear.weight": torch.randn(8, 4),
    }
    conv = convert_comfy_state_dict(sd)
    assert "layers.0.attention.to_q.weight" in conv
    assert "layers.0.attention.to_k.weight" in conv
    assert "layers.0.attention.to_v.weight" in conv
    assert torch.equal(torch.cat([conv["layers.0.attention.to_q.weight"], conv["layers.0.attention.to_k.weight"], conv["layers.0.attention.to_v.weight"]], dim=0), qkv)
    assert "layers.0.attention.to_out.0.weight" in conv
    assert "layers.0.attention.norm_q.weight" in conv
    assert "all_x_embedder.2-1.weight" in conv
    assert "all_final_layer.2-1.linear.weight" in conv


def test_z_image_vae_and_sampler():
    vae = Flux1AutoEncoder()
    pixels = torch.randn(1, 3, 16, 16)
    z = vae.encode(pixels)
    assert z.shape == (1, 16, 2, 2)
    rec = vae.decode(z)
    assert rec.shape == pixels.shape

    noise = torch.randn(1, 16, 2, 2)
    out = sampling.sample(lambda x, s, pos: torch.zeros_like(x), noise, steps=4, cfg=1.0)
    assert torch.allclose(out, noise)


def test_z_image_registered_in_specs_plugins_slots_and_template():
    assert "Z-Image" in FAMILIES
    for arch in ("Z-Image-Turbo", "Z-Image"):
        assert arch in DIT_SPECS
        spec = DIT_SPECS[arch]
        assert spec["recommended_vae"] in VAE_SPECS
        assert spec["recommended_text_encoder"] in TEXT_ENCODER_SPECS
        plugin = find_model_plugin(arch)
        assert plugin is not None and plugin.training_ready is True

    z_slots = [s for s in SLOTS if s.family.startswith("Z-Image")]
    assert len(z_slots) >= 3

    tpl_path = Path(__file__).resolve().parents[2] / "templates" / "34_z_image_turbo_lora.json"
    tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
    assert tpl["family"] == "Z-Image"
    assert any(n["type"] == "dit_model" and n["params"]["architecture"] == "Z-Image-Turbo" for n in tpl["nodes"])
