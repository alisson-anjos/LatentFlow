"""End-to-end tests for LatentFlow Model Architect (modular build, clone, safetensors inference, scratch train, export)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from latentflow.architect import (
    CLONE_PRESET_NAMES,
    ArchitectureBlueprint,
    BlockStackSpec,
    CompiledArchitecture,
    InputStemSpec,
    OutputHeadSpec,
    clone_preset_blueprint,
    export_standalone_model,
    infer_blueprint_from_safetensors,
    inspect_blueprint,
    train_from_scratch,
)
from latentflow.core.compiler import GraphCompiler
from latentflow.core.registry import NodeRegistry
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload
import latentflow.nodes  # noqa: F401
import latentflow.execution.nodes  # noqa: F401


@pytest.mark.parametrize("preset_name", CLONE_PRESET_NAMES)
def test_all_clone_presets_compile_and_compute_loss(preset_name: str) -> None:
    bp = clone_preset_blueprint(preset_name, scale="nano (~5M)")
    # Shrink spatial/vocab slightly so CPU test runs in <0.5s per preset
    bp.stem.sample_height = 8
    bp.stem.sample_width = 8
    bp.stem.sample_frames = 2 if bp.modality == "video_dit" else 1
    if bp.modality == "llm":
        bp.stem.vocab_size = 128
        bp.head.vocab_size = 128
    info = inspect_blueprint(bp)
    assert info["total_params"] > 0
    assert len(info["shape_trace"]) >= 3

    model = CompiledArchitecture(bp)
    exact = model.exact_param_counts()
    assert exact["total_params"] > 0

    if bp.modality == "llm":
        x = torch.randint(0, 128, (2, 16), dtype=torch.long)
        loss = model.compute_loss(x)
    elif bp.modality == "audio_dit":
        x = torch.randn(2, bp.stem.in_channels, bp.stem.sample_audio_len)
        cond = torch.randn(2, 4, bp.stem.cond_dim) if bp.stem.cond_dim > 0 else None
        loss = model.compute_loss(x, cond=cond)
    elif bp.modality in ("video_dit", "omni_av_dit"):
        x = torch.randn(2, bp.stem.in_channels, 2, 8, 8)
        cond = torch.randn(2, 4, bp.stem.cond_dim) if bp.stem.cond_dim > 0 else None
        audio = torch.randn(2, bp.stem.audio_channels, bp.stem.sample_audio_len) if bp.modality == "omni_av_dit" else None
        loss = model.compute_loss(x, cond=cond, audio=audio)
    else:
        x = torch.randn(2, bp.stem.in_channels, 8, 8)
        cond = torch.randn(2, 4, bp.stem.cond_dim) if bp.stem.cond_dim > 0 else None
        guide = torch.randn(2, bp.stem.guide_channels, 8, 8) if bp.stem.guide_channels > 0 else None
        loss = model.compute_loss(x, cond=cond, guide=guide)

    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0


def test_omni_av_and_headswap_euler_sampling_and_live_visualizer(tmp_path: Path) -> None:
    from latentflow.architect.graph_inspect import list_preset_summaries, resolve_graph_blueprints
    from latentflow.architect.trainer import render_sample_preview
    from latentflow.assistant.prompt.template import build_prompt

    # 1. Omni Video+Audio DiT real Euler sampling + PNG strip preview
    bp_omni = clone_preset_blueprint("MiniMax-H3 Omni (3D Video + 1D Audio Joint DiT)", scale="nano (~5M)")
    bp_omni.stem.sample_height = 8
    bp_omni.stem.sample_width = 8
    bp_omni.stem.sample_frames = 2
    bp_omni.stem.sample_audio_len = 16
    m_omni = CompiledArchitecture(bp_omni)
    samp = m_omni.sample_euler(batch_size=1, steps=3, seed=7)
    assert "video" in samp and "audio" in samp
    png = render_sample_preview(samp, tmp_path / "omni_preview.png")
    assert png.is_file() and png.stat().st_size > 100

    # 2. Live Visualizer graph resolution & Side-by-Side presets
    presets = list_preset_summaries(scale="micro (~25M)")
    assert len(presets) == len(CLONE_PRESET_NAMES)
    resolved = resolve_graph_blueprints(
        nodes=[
            {"id": "s", "type": "arch_input_stem", "params": {"name": "LiveHS", "modality": "image_dit", "hidden_size": 128, "in_channels": 16, "guide_channels": 16}},
            {"id": "b", "type": "arch_block_stack", "params": {"block_type": "mmdit_block", "num_layers": 2, "num_heads": 4}},
        ],
        edges=[{"id": "e1", "source": "s", "target": "b"}],
    )
    assert len(resolved) == 1
    assert resolved[0]["blueprint"]["name"] == "LiveHS"
    assert resolved[0]["summary"]["total_layers"] == 2

    # 3. Assistant system prompt knows Model Architect
    prompt = build_prompt({"tab_id": "t1", "locale": "pt"})
    assert "Model Architect" in prompt and "arch_clone" in prompt and "omni_av_dit" in prompt


@pytest.mark.parametrize("opt_name", ["Muon", "CAME"])
def test_architect_multi_optimizers(tmp_path: Path, opt_name: str) -> None:
    bp = clone_preset_blueprint("Z-Image / Lumina2 (Single-Stream DiT)", scale="nano (~5M)")
    bp.stem.sample_height = 8
    bp.stem.sample_width = 8
    model = CompiledArchitecture(bp)
    res = train_from_scratch(
        model,
        tmp_path / f"opt_{opt_name}",
        steps=2,
        batch_size=2,
        lr=1e-3,
        optimizer_type=opt_name,
        precision="fp32",
        ema_decay=0.99,
        device_str="cpu",
    )
    assert res["steps_completed"] == 2
    assert opt_name.lower() in res["optimizer"].lower()


def test_modular_from_scratch_train_export_and_clone_safetensors(tmp_path: Path) -> None:
    bp = ArchitectureBlueprint(
        name="ScratchHybridMoE",
        modality="image_dit",
        stem=InputStemSpec(
            stem_type="patch_embed_2d",
            in_channels=4,
            patch_size=2,
            hidden_size=64,
            cond_dim=64,
            pos_encoding="rope_2d",
            sample_height=8,
            sample_width=8,
        ),
        stacks=[
            BlockStackSpec(
                name="mmdit_stage",
                block_type="mmdit_block",
                num_layers=1,
                hidden_size=64,
                num_heads=4,
                num_kv_heads=4,
                attention_type="mha",
                ffn_type="swiglu",
            ),
            BlockStackSpec(
                name="moe_stage",
                block_type="dit_block",
                num_layers=1,
                hidden_size=64,
                num_heads=4,
                num_kv_heads=2,
                attention_type="gqa",
                ffn_type="moe",
                num_experts=4,
                top_k=2,
                shared_expert=True,
            ),
        ],
        head=OutputHeadSpec(head_type="unpatchify_2d", out_channels=4, patch_size=2, objective="flow_matching"),
    )
    model = CompiledArchitecture(bp)
    out_dir = tmp_path / "scratch_out"
    res = train_from_scratch(
        model,
        out_dir,
        steps=3,
        batch_size=2,
        lr=1e-3,
        precision="fp32",
        grad_checkpointing=False,
        device_str="cpu",
    )
    assert res["steps_completed"] == 3
    assert Path(res["weights_path"]).is_file()
    assert Path(res["config_path"]).is_file()
    assert Path(res["code_path"]).is_file()

    # Zero-VRAM header inference from exported .safetensors reproduces exact blueprint
    inferred = infer_blueprint_from_safetensors(res["weights_path"])
    assert inferred.name == "ScratchHybridMoE"
    assert len(inferred.stacks) == 2
    assert inferred.stacks[1].ffn_type == "moe"

    # Warm-start into a freshly initialized model copies 100% of tensors
    fresh = CompiledArchitecture(inferred)
    ws = fresh.warm_start_from_safetensors(res["weights_path"])
    assert ws["loaded_tensors"] == ws["total_model_tensors"]
    assert ws["skipped_shape_mismatch"] == 0


def test_architect_nodes_registered_and_graph_validates() -> None:
    expected = {
        "arch_clone",
        "arch_input_stem",
        "arch_block_stack",
        "arch_output_head",
        "arch_compile",
        "arch_train_scratch",
        "arch_export",
    }
    for ntype in expected:
        cls = NodeRegistry.get(ntype)
        assert cls is not None, f"Missing node {ntype}"
        assert cls.spec.category == "Model Architect"

    payload = GraphPayload(
        name="Architect Test",
        nodes=[
            GraphNode(id="n1", type="arch_input_stem", params={"name": "TinyDiT", "hidden_size": 64, "in_channels": 4}),
            GraphNode(id="n2", type="arch_block_stack", params={"block_type": "dit_block", "num_layers": 2, "num_heads": 4}),
            GraphNode(id="n3", type="arch_output_head", params={"head_type": "unpatchify_2d", "out_channels": 4}),
            GraphNode(id="n4", type="arch_compile", params={}),
            GraphNode(id="n5", type="arch_train_scratch", params={"steps": 2, "batch_size": 1}),
        ],
        edges=[
            GraphEdge(id="e1", source="n1", source_handle="arch", target="n2", target_handle="arch"),
            GraphEdge(id="e2", source="n2", source_handle="arch", target="n3", target_handle="arch"),
            GraphEdge(id="e3", source="n3", source_handle="arch", target="n4", target_handle="arch"),
            GraphEdge(id="e4", source="n4", source_handle="model", target="n5", target_handle="model"),
        ],
    )
    val = GraphCompiler.validate(payload)
    assert val.valid, f"Graph validation failed: {val.issues}"


def test_train_from_scratch_emits_full_telemetry_and_block_grads(tmp_path: Path):
    import asyncio
    from types import SimpleNamespace
    from latentflow.architect import CompiledArchitecture, clone_preset_blueprint, train_from_scratch
    from latentflow.execution.live import LiveGraph

    bp = clone_preset_blueprint("flux2_klein_4b", scale="nano")
    model = CompiledArchitecture(bp)
    expected_blocks = sum(len(stack) for stack in model.stacks)
    assert expected_blocks > 0

    received: list[dict] = []
    train_from_scratch(
        model,
        tmp_path / "telemetry_run",
        steps=3,
        batch_size=1,
        precision="fp32",
        device_str="cpu",
        track_block_grads=True,
        on_metrics=lambda info: received.append(info),
    )
    assert len(received) == 3
    last = received[-1]
    assert last["step"] == 3 and last["max_steps"] == 3
    assert isinstance(last["loss"], float) and last["loss"] > 0
    assert isinstance(last["grad_norm"], float) and last["grad_norm"] >= 0
    assert isinstance(last["psnr"], float)
    assert isinstance(last["step_ms"], float) and last["step_ms"] >= 0
    assert isinstance(last["block_grads"], list) and len(last["block_grads"]) == expected_blocks
    assert all(isinstance(g, float) and g >= 0 for g in last["block_grads"])

    # Verify LiveGraph persists step_metrics and sample_preview identically to standard trainer
    session = SimpleNamespace(tab_id="t1", run_id="r_test_arch_telemetry", metrics=[], samples=[])
    sent: list[dict] = []

    async def _bc(ev: dict) -> None:
        sent.append(ev)

    lg = LiveGraph(session, _bc)
    asyncio.run(lg.event({"type": "step_metrics", **last}))
    asyncio.run(lg.event({"type": "sample_preview", "step": 3, "image": "data:image/png;base64,AA==", "loss": last["loss"]}))
    assert len(session.metrics) == 1
    assert session.metrics[0]["block_grads"] == last["block_grads"]
    assert len(session.samples) == 1
    assert session.samples[0]["step"] == 3
    assert len(sent) == 2


def test_model_surgery_freeze_and_controlnet_preprocessors(tmp_path: Path):
    from PIL import Image
    from latentflow.architect import (
        ArchitectureBlueprint,
        BlockStackSpec,
        CompiledArchitecture,
        InputStemSpec,
        OutputHeadSpec,
        inspect_blueprint,
        train_from_scratch,
    )
    from latentflow.core.registry import NodeRegistry

    # 1. Verify frozen stem + frozen base stack + trainable zero-init ControlNet stack
    bp = ArchitectureBlueprint(
        name="SurgeryTest",
        modality="image_dit",
        stem=InputStemSpec(hidden_size=64, sample_height=8, sample_width=8, cond_dim=0, frozen=True),
        stacks=[
            BlockStackSpec(name="pretrained_base", num_layers=1, hidden_size=64, num_heads=4, num_kv_heads=4, frozen=True),
            BlockStackSpec(name="controlnet_branch", num_layers=1, hidden_size=64, num_heads=4, num_kv_heads=4, frozen=False, zero_init_residual=True),
        ],
        head=OutputHeadSpec(out_channels=16, patch_size=2, frozen=True),
    )
    info = inspect_blueprint(bp)
    assert info["frozen_params"] > 0 and info["trainable_params"] > 0
    model = CompiledArchitecture(bp)
    assert all(not p.requires_grad for p in model.stem.parameters())
    assert all(not p.requires_grad for p in model.stacks[0].parameters())
    assert any(p.requires_grad for p in model.stacks[1].parameters())
    assert all(not p.requires_grad for p in model.head.parameters())

    res = train_from_scratch(
        model,
        tmp_path / "surgery_run",
        steps=2,
        batch_size=1,
        precision="fp32",
        device_str="cpu",
        save_every=1,
        keep_last_checkpoints=1,
        save_optimizer_state=True,
    )
    assert res["steps_completed"] == 2
    assert (tmp_path / "surgery_run" / "latest_training_state.pt").is_file()

    # 2. Verify Depth, Normal, Lineart ControlNet preprocessor nodes are registered & run cleanly
    img = Image.new("RGB", (64, 64), (120, 160, 200))
    for ntype in ("image_depth", "image_normal", "image_lineart"):
        assert NodeRegistry.get(ntype) is not None, f"{ntype} not registered"
    from latentflow.transforms.filters import DepthMap, Lineart, NormalMap
    import random

    rng = random.Random(0)
    assert DepthMap().work(img, {"contrast": 1.3, "smooth": 1.0, "invert": "near_white"}, rng).size == (64, 64)
    assert NormalMap().work(img, {"strength": 2.0, "smooth": 1.0}, rng).size == (64, 64)
    assert Lineart().work(img, {"style": "lineart_white_on_black", "detail": 1.5, "threshold": 1.8}, rng).size == (64, 64)


def test_live_decoder_matches_compiled_model_and_bypass():
    import json
    from pathlib import Path
    import latentflow.nodes
    from latentflow.architect.graph_inspect import inspect_graph

    path = Path(__file__).parents[2] / "templates/49_tiny_language_model.json"
    graph = json.loads(path.read_text())
    inspected = inspect_graph(graph["nodes"], graph["edges"], live=True)
    assert not inspected["issues"]
    live, = inspected["architectures"]
    assert live["node_id"] == "compile"
    assert live["parts"] == {"compile": "", "head": "head", "blocks": "stack:0", "stem": "stem"}
    assert live["summary"]["total_params"] == 14_653_056
    assert live["summary"]["exact_count"]
    assert live["blueprint"]["stacks"][0]["modulation"] == "none"
    assert live["blueprint"]["head"]["objective"] == "next_token_ce"
    next(n for n in graph["nodes"] if n["id"] == "blocks")["bypassed"] = True
    bypassed, = inspect_graph(graph["nodes"], graph["edges"], live=True)["architectures"]
    assert bypassed["node_id"] == "compile"
    assert bypassed["blueprint"]["stacks"] == []
    assert bypassed["blueprint"]["head"]["vocab_size"] == 4096
