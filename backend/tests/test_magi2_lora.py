from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from latentflow.core import model_file_map
from latentflow.core.arch_specs import DIT_SPECS, TEXT_ENCODER_SPECS, VAE_SPECS
from latentflow.core.compiler import GraphCompiler
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload
from latentflow.engine.model_tools.grids import ComfyGroupedA8
from latentflow.models import ModelRegistry
from latentflow.models.common.lora import inject_lora, load_lora, save_lora
from latentflow.models.common.w4a8 import PreadSafetensors, W4A8ConvRotLinear
from latentflow.models.magi2 import Magi2Config, Magi2Transformer
from latentflow.models.plugin_registry import find_model_plugin
from latentflow.training.backends import backend_class
from latentflow.training.backends.magi2 import DEFAULT_TARGETS
from latentflow.training.memory.plan import unsupported_memory


def test_magi2_registered_everywhere() -> None:
    assert "MAGI-2" in DIT_SPECS
    assert DIT_SPECS["MAGI-2"]["expected_vae_channels"] == 48
    assert DIT_SPECS["MAGI-2"]["expected_text_dim"] == 5120
    assert "MAGI-2 Video VAE (48ch 16x4x Wan2.2 + EAR Audio)" in VAE_SPECS
    assert "Qwen3.5-27B (Layer 61 · 5120d · MAGI-2 W4A8)" in TEXT_ENCODER_SPECS

    plugin = find_model_plugin("MAGI-2")
    assert plugin is not None and plugin.training_ready and plugin.trainer_hook is not None
    assert find_model_plugin("magi2") is plugin
    assert "magi2" in {d.id for d in ModelRegistry.list_descriptors()}
    assert backend_class("MAGI-2").name == "MAGI-2"
    assert unsupported_memory({"architecture": "MAGI-2", "quantization": "w4a8", "offload_strategy": "layer_offload_pinned"}) == []

    slot_repos = {(s.family, s.repo, s.key) for s in model_file_map.SLOTS}
    assert ("MAGI-2", "Alissonerdx/MAGI-2-ComfyUI", "magi2_w4a8_int.safetensors") in slot_repos
    assert ("MAGI-2", "Alissonerdx/MAGI-2-ComfyUI", "qwen3.5_27b_w4a8_int.safetensors") in slot_repos


def test_magi2_template_validates_zero_mismatches() -> None:
    import latentflow.nodes  # noqa: F401  (registers node specs for standalone pytest)

    tpath = Path(__file__).resolve().parents[2] / "templates" / "54_magi2_w4a8_video_lora.json"
    raw = json.loads(tpath.read_text(encoding="utf-8"))
    payload = GraphPayload(
        name=raw["name"],
        modality=raw["modality"],
        nodes=[GraphNode(**n) for n in raw["nodes"]],
        edges=[
            GraphEdge(
                id=e["id"],
                source=e["source"],
                source_handle=e["sourceHandle"],
                target=e["target"],
                target_handle=e["targetHandle"],
            )
            for e in raw["edges"]
        ],
    )
    res = GraphCompiler.validate(payload)
    assert res.valid, f"Template failed validation: {res.issues}"
    mismatches = [i.message for i in res.issues if "mismatch" in i.message.lower()]
    assert not mismatches, f"Template had mismatches: {mismatches}"


def test_magi2_distill_template_validates_zero_mismatches() -> None:
    import latentflow.nodes  # noqa: F401  (registers node specs for standalone pytest)

    tpath = Path(__file__).resolve().parents[2] / "templates" / "55_magi2_w4a8_video_distill.json"
    raw = json.loads(tpath.read_text(encoding="utf-8"))
    payload = GraphPayload(
        name=raw["name"],
        modality=raw["modality"],
        nodes=[GraphNode(**n) for n in raw["nodes"]],
        edges=[
            GraphEdge(
                id=e["id"],
                source=e["source"],
                source_handle=e["sourceHandle"],
                target=e["target"],
                target_handle=e["targetHandle"],
            )
            for e in raw["edges"]
        ],
    )
    res = GraphCompiler.validate(payload)
    assert res.valid, f"Distill template failed validation: {res.issues}"
    mismatches = [i.message for i in res.issues if "mismatch" in i.message.lower()]
    assert not mismatches, f"Distill template had mismatches: {mismatches}"
    node_types = {n["type"] for n in raw["nodes"]}
    assert {"base_distillation", "noise_scheduler", "lora_adapter", "dit_model"} <= node_types


def test_magi2_w4a8_streaming_lora_train_and_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("comfy_kitchen")
    torch.manual_seed(0)
    device = torch.device("cpu")
    cfg = Magi2Config(
        hidden_size=512,
        num_layers=4,
        num_heads_q=8,
        num_heads_kv=2,
        head_dim=64,
        dense_intermediate_size=256,
        dense_first_layers=1,
        dense_last_layers=1,
        num_moe_heads=2,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=256,
        shared_intermediate_size=256,
        modality_intermediate_size=256,
        video_channels=4,
        audio_channels=8,
        text_dim=32,
        video_patch_size=(1, 1, 1),
    )

    # Quantize a single layer's projection + MoE expert bank into a real W4A8 ConvRot safetensors file
    fmt = ComfyGroupedA8(4)
    tensors: dict[str, torch.Tensor] = {}

    def pack_tensor(prefix: str, weight: torch.Tensor) -> None:
        stored, _ = fmt.quantize_chunked(weight, device)
        for suffix, tensor in stored.tensors.items():
            tensors[f"{prefix}.{suffix}"] = tensor
        tensors[f"{prefix}.comfy_quant"] = torch.tensor(list(json.dumps(stored.description).encode("utf-8")), dtype=torch.uint8)

    # Pack layer 1 (MoE) linear_qkv (3 modalities stacked: 3 * (8*64 + 2*2*64) = 3 * 768) and expert banks
    pack_tensor("block.layers.1.attn.linear_qkv", torch.randn(3 * 768, 512) * 0.1)
    pack_tensor("block.layers.1.mlp.moe_mlp.W_gate_up", torch.randn(8, 512, 256) * 0.1)
    pack_tensor("block.layers.1.mlp.moe_mlp.W_down", torch.randn(8, 256, 256) * 0.1)
    ckpt = tmp_path / "mini_magi2_w4a8.safetensors"
    save_file(tensors, str(ckpt))

    model = Magi2Transformer(cfg).to(device)
    reader = PreadSafetensors(ckpt)
    model.attach_w4a8_streamer(reader, device, ram_cache_gb=0.0)
    assert isinstance(model.block.layers[1].attn.linear_qkv.proj_0, W4A8ConvRotLinear)

    # Inject LoRA on all layers (and verify block_filter works cleanly too)
    trainable = inject_lora(model, DEFAULT_TARGETS, rank=4, alpha=4.0, adapter=False, device=device, block_filter="1-2")
    assert len(trainable) > 0
    model.gradient_checkpointing = True

    opt = torch.optim.AdamW(trainable, lr=1e-2)
    vid = torch.randn(1, 4, 2, 2, 2)
    aud = torch.randn(1, 4, 8)
    txt = torch.randn(1, 3, 32)
    s_v = torch.tensor([0.5])
    s_a = torch.tensor([0.5])

    losses = []
    for _ in range(2):
        opt.zero_grad()
        v_out, a_out = model(vid, aud, txt, s_v, s_a)
        loss = v_out.pow(2).mean() + a_out.pow(2).mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
        assert any(p.grad.abs().sum().item() > 0 for p in trainable)
        opt.step()
        losses.append(loss.item())

    # Verify save_lora -> load_lora roundtrip
    lora_path = tmp_path / "magi2_lora.safetensors"
    n_saved = save_lora(model, lora_path, {"base_model": "MAGI-2"})
    assert n_saved > 0 and lora_path.is_file()
    loaded = load_lora(model, lora_path)
    assert loaded > 0
    model.close_streamer()
