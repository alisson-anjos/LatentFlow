from __future__ import annotations

import json
from pathlib import Path


from latentflow.core import model_file_map
from latentflow.core.arch_specs import DIT_SPECS, TEXT_ENCODER_SPECS, VAE_SPECS
from latentflow.core.compiler import GraphCompiler
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload
from latentflow.models import ModelRegistry
from latentflow.models.plugin_registry import find_model_plugin
from latentflow.training.backends import backend_class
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
