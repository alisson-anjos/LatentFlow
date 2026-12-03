from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

from latentflow.models.common.platos_bundle import save_bundle


def key(donor, target, scale=1.):
    return SimpleNamespace(R=torch.randn(donor, target), scale=torch.tensor([scale]),
                           donor_mean=torch.zeros(donor), target_mean=torch.zeros(target), metadata={"format": "platos_key_v1"})


def test_full_bundle_keeps_text_vision_and_loader_scaling(tmp_path):
    text = {"layers.0.self_attn.q_proj": (torch.randn(2, 4), torch.randn(4, 2))}
    vision = {"visual.blocks.0.attn.qkv": (torch.randn(2, 6), torch.randn(18, 2))}
    vk = key(6, 8, 2.)
    path = save_bundle(key(4, 8), tmp_path / "bundle.safetensors", text_pairs=text, text_rank=2, text_alpha=4,
                       vision_key=vk, vision_pairs=vision, vision_rank=2, vision_alpha=2)
    with safe_open(str(path), framework="pt") as sf:
        assert sf.metadata()["has_te_lora"] == sf.metadata()["has_vis_lora"] == "true"
        assert sf.get_tensor("te_lora.layers.0.self_attn.q_proj.lora_A").shape == (2, 4)
        assert sf.get_tensor("vis_lora.visual.blocks.0.attn.qkv.lora_B").shape == (18, 2)
        torch.testing.assert_close(sf.get_tensor("vision_R"), vk.R * 2)


def test_incomplete_vision_bundle_is_refused(tmp_path):
    with pytest.raises(ValueError, match="requires its calibrated"):
        save_bundle(key(4, 8), tmp_path / "bad.safetensors", text_pairs={}, text_rank=2, text_alpha=2,
                    vision_pairs={"visual": (torch.randn(2, 4), torch.randn(4, 2))})
