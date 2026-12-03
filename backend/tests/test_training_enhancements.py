"""Unit and template tests for PureCAME, block-targeted LoRA, partial/auto grad checkpointing,
clean-end likeness curriculum, and universal Assistant/Context LoRA support."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import latentflow.nodes  # noqa: F401
from latentflow.core.compiler import GraphCompiler
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload
from latentflow.engine.noise_schedule import sample_sigma_grid, sample_timesteps
from latentflow.engine.optimizers import PureCAMEOptimizer, build_optimizer
from latentflow.engine.training_gate import training_block_reason
from latentflow.models.common.lora import inject_lora, matching_linears, matches_block_filter, parse_block_filter
from latentflow.models.minimax_h3.image_sampling import SIGMAS as H3_SIGMAS
from latentflow.training.backends.flux2_klein import Flux2KleinBackend
from latentflow.training.backends.ltx2 import Ltx2Backend
from latentflow.training.backends.minimax_h3_image import MiniMaxH3ImageBackend
from latentflow.training.backends.minimax_h3_video import MiniMaxH3VideoBackend
from latentflow.training.backends.moss_image import MossImageBackend
from latentflow.training.backends.qwen_image21 import QwenImage21Backend
from latentflow.training.memory.checkpointing import configure_gradient_checkpointing


def test_pure_came_optimizer_steps_2d_and_1d():
    lin = nn.Linear(16, 8, bias=True)
    opt, label = build_optimizer(lin.parameters(), {"optimizer_type": "CAME", "learning_rate": 5e-5, "weight_decay": 0.01})
    assert isinstance(opt, PureCAMEOptimizer)
    assert "CAME" in label

    x = torch.randn(4, 16)
    target = torch.randn(4, 8)
    initial_loss = float(torch.nn.functional.mse_loss(lin(x), target).item())
    for _ in range(15):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(lin(x), target)
        loss.backward()
        opt.step()
    final_loss = float(torch.nn.functional.mse_loss(lin(x), target).item())
    assert final_loss < initial_loss


def test_block_filter_parsing_and_targeted_lora_injection():
    class DualLike(nn.Module):
        def __init__(self):
            super().__init__()
            self.double_blocks = nn.ModuleList([nn.Sequential(nn.Linear(8, 8)) for _ in range(10)])
            self.single_blocks = nn.ModuleList([nn.Sequential(nn.Linear(8, 8)) for _ in range(20)])

    model = DualLike()
    # Style blocks map: double_blocks:0-7 and single_blocks:0-1 -> 8 + 2 = 10 layers
    style_names = matching_linears(model, [r"0"], block_filter="double_blocks:0-7,single_blocks:0-1")
    assert len(style_names) == 10
    assert "double_blocks.0.0" in style_names
    assert "double_blocks.8.0" not in style_names
    assert "single_blocks.1.0" in style_names
    assert "single_blocks.2.0" not in style_names

    # Identity blocks map: single_blocks:1-16 -> 16 layers
    params = inject_lora(model, [r"0"], rank=4, alpha=4.0, block_filter="single_blocks:1-16")
    assert len(params) == 32  # lora_down + lora_up for 16 linears

    # Generic numeric range without container name matches index in any block list
    assert matches_block_filter("layers.3.proj.q", "2-5") is True
    assert matches_block_filter("layers.6.proj.q", "2-5") is False
    assert parse_block_filter("double_blocks:0-7,single_blocks:0-1") == [
        ("double_blocks", 0, 7),
        ("single_blocks", 0, 1),
    ]
    with pytest.raises(ValueError):
        parse_block_filter("single_blocks:9-3")


def test_partial_and_auto_gradient_checkpointing():
    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8)

        def forward(self, x):
            return self.proj(x)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([TinyBlock() for _ in range(8)])
            self.gradient_checkpointing = False
            self.gradient_checkpoint_blocks = None

    m = TinyModel()
    ckpt_n, total, mode = configure_gradient_checkpointing(m, True, "partial_50", torch.device("cpu"))
    assert (ckpt_n, total, mode) == (4, 8, "partial_50")
    assert m.gradient_checkpointing is True and m.gradient_checkpoint_blocks == 4

    ckpt_n, total, mode = configure_gradient_checkpointing(m, True, "partial_25", torch.device("cpu"))
    assert (ckpt_n, total, mode) == (2, 8, "partial_25")

    ckpt_n, total, mode = configure_gradient_checkpointing(m, False, "partial_50", torch.device("cpu"))
    assert (ckpt_n, total, mode) == (0, 8, "off")
    assert m.gradient_checkpointing is False


def test_clean_end_likeness_shifts_late_training_and_sigma_grid():
    early = sample_timesteps({"distribution": "clean_end_likeness", "min_t": 0.05, "max_t": 0.98}, count=500, seed=42, progress=0.0)
    late = sample_timesteps({"distribution": "clean_end_likeness", "min_t": 0.05, "max_t": 0.98}, count=500, seed=42, progress=1.0)
    assert float(np.mean(late)) > float(np.mean(early)) + 0.12

    early_sigmas = [sample_sigma_grid(H3_SIGMAS, {"distribution": "clean_end_likeness"}, progress=0.0, seed=i) for i in range(200)]
    late_sigmas = [sample_sigma_grid(H3_SIGMAS, {"distribution": "clean_end_likeness"}, progress=1.0, seed=i) for i in range(200)]
    assert float(np.mean(late_sigmas)) < float(np.mean(early_sigmas))


def test_all_six_backends_allow_assistant_and_context_lora():
    for cls in (
        Flux2KleinBackend,
        MiniMaxH3ImageBackend,
        MiniMaxH3VideoBackend,
        QwenImage21Backend,
        MossImageBackend,
        Ltx2Backend,
    ):
        assert getattr(cls, "supports_assistant", False) is True

    for arch in ("MOSS-Image", "FLUX.2-Klein-9B", "Qwen-Image-2.1", "MiniMax-H3-Image"):
        nodes = [
            GraphNode(id="dit", type="dit_model", params={"architecture": arch}),
            GraphNode(
                id="lora",
                type="lora_adapter",
                params={"distillation_adapter_path": "./workspace/runs/char_lora.safetensors"},
            ),
            GraphNode(id="tr", type="trainer_engine", params={}),
        ]
        assert training_block_reason(nodes) is None, arch


def test_six_new_character_and_style_templates_validate_cleanly():
    templates_dir = Path(__file__).resolve().parents[2] / "templates"
    new_files = [
        "27_moss_image_character_lora.json",
        "28_moss_image_style_came_lora.json",
        "29_flux2_klein_9b_character_blocks_lora.json",
        "30_flux2_klein_9b_style_blocks_lora.json",
        "31_h3_image_character_likeness_lora.json",
        "32_qwen_image_2_1_character_lora.json",
    ]
    for fname in new_files:
        raw = json.loads((templates_dir / fname).read_text(encoding="utf-8"))
        nodes = [GraphNode(**n) for n in raw["nodes"]]
        edges = [
            GraphEdge(
                id=e["id"],
                source=e["source"],
                source_handle=e["sourceHandle"],
                target=e["target"],
                target_handle=e["targetHandle"],
            )
            for e in raw["edges"]
        ]
        payload = GraphPayload(name=raw["name"], modality=raw["modality"], nodes=nodes, edges=edges)
        res = GraphCompiler.validate(payload)
        assert res.valid, f"{fname} invalid: {res.issues}"
        mismatches = [i.message for i in res.issues if "mismatch" in i.message.lower()]
        assert not mismatches, f"{fname} tensor mismatches: {mismatches}"
        block_reason = training_block_reason(nodes)
        assert block_reason is None, f"{fname} blocked by training_gate: {block_reason}"
