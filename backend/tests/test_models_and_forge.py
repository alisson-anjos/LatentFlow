from __future__ import annotations

import asyncio
import json
from pathlib import Path

from PIL import Image

from latentflow.core.arch_specs import DIT_SPECS
from latentflow.core.compiler import GraphCompiler
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload
from latentflow.engine.runner import TrainingManager
from latentflow.models import ModelRegistry


def test_all_six_target_models_registered_and_specified() -> None:
    expected_arch_keys = [
        "MiniMax-H3-Image",
        "MiniMax-H3-Video-Ref2VA",
        "MiniMax-H3-Video-FL2VA",
        "FLUX.2-Klein-9B",
        "FLUX.2-Klein-4B",
        "Qwen-Image-2.1",
        "MOSS-Image",
    ]
    for key in expected_arch_keys:
        assert key in DIT_SPECS, f"Missing DIT_SPECS entry for {key}"
        spec = DIT_SPECS[key]
        assert spec["expected_vae_channels"] > 0
        assert spec["expected_text_dim"] > 0
        assert spec["layers"]

    model_ids = {d.id for d in ModelRegistry.list_descriptors()}
    for mid in (
        "h3_image",
        "minimax_h3_video_ref2va",
        "minimax_h3_video_fl2va",
        "flux_klein",
        "flux2_klein_4b",
        "qwen_image_2_1",
        "moss_image",
    ):
        assert mid in model_ids, f"Missing ModelRegistry adapter for {mid}"


def test_new_templates_validate_zero_mismatches() -> None:
    templates_dir = Path(__file__).resolve().parents[2] / "templates"
    for fname in (
        "09_h3_video_ref2va_guide_lora.json",
        "10_h3_video_fl2va_anchor_lora.json",
        "11_qwen_image_2_1_rgba_edit.json",
        "12_moss_image_sft_lora.json",
    ):
        raw = json.loads((templates_dir / fname).read_text(encoding="utf-8"))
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
        assert res.valid, f"Template {fname} failed validation: {res.issues}"
        mismatches = [i.message for i in res.issues if "mismatch" in i.message.lower()]
        assert not mismatches, f"Template {fname} had tensor mismatches: {mismatches}"


def test_real_dataset_forge_writes_images_and_captions_to_disk(tmp_path: Path) -> None:
    src_dir = tmp_path / "raw_imgs"
    out_dir = tmp_path / "forged_ds"
    src_dir.mkdir()

    for i in range(3):
        Image.new("RGB", (128, 96), color=(50 * i, 120, 200)).save(src_dir / f"sample_{i}.png")
        (src_dir / f"sample_{i}.txt").write_text(f"a studio photo of subject {i}", encoding="utf-8")

    graph = GraphPayload(
        name="Real Dataset Forge Test",
        tab_id="tab_forge",
        modality="image",
        nodes=[
            GraphNode(
                id="ds",
                type="dataset_loader",
                params={
                    "source_type": "local_folder",
                    "source_uri": str(src_dir),
                    "modality": "image",
                    "resolution": "custom",
                    "custom_width": 64,
                    "custom_height": 64,
                    "batch_size": 1,
                    "iteration_mode": "all_once",
                },
            ),
            GraphNode(id="aug", type="dataset_augment", params={"aspect_bucketing": True}),
            GraphNode(
                id="save",
                type="save_to_disk",
                params={
                    "output_dir": str(out_dir),
                    "image_format": "png",
                    "write_sidecar_txt": True,
                    "write_metadata_jsonl": True,
                },
            ),
        ],
        edges=[
            GraphEdge(id="e1", source="ds", source_handle="media", target="aug", target_handle="media"),
            GraphEdge(id="e2", source="ds", source_handle="text", target="aug", target_handle="text"),
            GraphEdge(id="e3", source="aug", source_handle="media", target="save", target_handle="media"),
            GraphEdge(id="e4", source="aug", source_handle="text", target="save", target_handle="text"),
        ],
    )

    plan = GraphCompiler.compile(graph)
    mgr = TrainingManager()

    async def _run() -> None:
        await mgr.start(plan, tab_id="tab_forge")
        sess = mgr._sessions["tab_forge"]
        assert sess.task is not None
        await sess.task

    asyncio.run(_run())

    pngs = sorted(out_dir.glob("*.png"))
    txts = sorted(out_dir.glob("*.txt"))
    assert len(pngs) == 3
    assert len(txts) == 3
    assert (out_dir / "metadata.jsonl").exists()
    with Image.open(pngs[0]) as im:
        assert im.size == (64, 64)


def test_simulation_runs_but_never_writes_a_checkpoint() -> None:
    graph = GraphPayload(
        name="Real Torch LoRA + TensorAdapter Test",
        tab_id="tab_torch_ckpt",
        modality="image",
        nodes=[
            GraphNode(id="ds", type="dataset_loader", params={"source_uri": "./workspace/datasets/demo", "batch_size": 1}),
            GraphNode(id="vae", type="vae_encoder", params={"vae_type": "FLUX.2 32ch VAE (32ch 8x Patch-128)"}),
            GraphNode(id="adp", type="tensor_adapter", params={"adapter_kind": "mlp_connector", "target_channels_or_dim": 24, "trainable": True}),
            GraphNode(id="lora", type="lora_adapter", params={"adapter_type": "LoRA", "rank": 8, "alpha": 8}),
            GraphNode(id="dit", type="dit_model", params={"architecture": "MiniMax-H3-Image"}),
            GraphNode(id="loss", type="custom_loss", params={"formula": "mse(pred, target)"}),
            GraphNode(id="opt", type="optimizer", params={"optimizer_type": "AdamW8bit", "learning_rate": 0.0002}),
            GraphNode(id="tr", type="trainer_engine", params={"max_steps": 4, "sample_every": 2, "simulation_mode": True}),
        ],
        edges=[
            GraphEdge(id="e1", source="ds", source_handle="media", target="vae", target_handle="media"),
            GraphEdge(id="e2", source="vae", source_handle="latent", target="adp", target_handle="latent"),
            GraphEdge(id="e3", source="adp", source_handle="latent", target="dit", target_handle="latent"),
            GraphEdge(id="e4", source="lora", source_handle="lora", target="dit", target_handle="lora"),
            GraphEdge(id="e5", source="dit", source_handle="prediction", target="loss", target_handle="prediction"),
            GraphEdge(id="e6", source="adp", source_handle="latent", target="loss", target_handle="target_latent"),
            GraphEdge(id="e7", source="dit", source_handle="model", target="opt", target_handle="model"),
            GraphEdge(id="e8", source="loss", source_handle="loss", target="tr", target_handle="loss"),
            GraphEdge(id="e9", source="opt", source_handle="optimizer", target="tr", target_handle="optimizer"),
        ],
    )

    plan = GraphCompiler.compile(graph)
    mgr = TrainingManager()

    async def _run() -> str:
        rid = await mgr.start(plan, tab_id="tab_torch_ckpt")
        sess = mgr._sessions["tab_torch_ckpt"]
        assert sess.task is not None
        await sess.task
        return rid

    run_id = asyncio.run(_run())
    run_dir = Path(__file__).resolve().parents[2] / "workspace" / "runs" / run_id
    assert not list(run_dir.glob("*.safetensors")), "Simulation must not export weights"
    assert mgr._sessions["tab_torch_ckpt"].status == "completed"


def test_training_without_a_real_backend_is_blocked() -> None:
    from latentflow.engine.training_gate import training_block_reason

    flux = [GraphNode(id="dit", type="dit_model", params={"architecture": "FLUX.2 Klein (4B Base)"}),
            GraphNode(id="tr", type="trainer_engine", params={})]
    assert training_block_reason(flux) is None
    assert training_block_reason([*flux, GraphNode(id="rl", type="rl_objective")]) is None
    assert "DPO" in training_block_reason([*flux, GraphNode(id="rl", type="rl_objective", params={"algorithm": "DPO"})])
    assert training_block_reason([*flux, GraphNode(id="fl", type="facial_pose_loss")]) is None
    assert "dwpose" in training_block_reason([*flux, GraphNode(id="fl", type="facial_pose_loss", params={"detector": "dwpose_wholebody"})])
    assert training_block_reason([*flux, GraphNode(id="pl", type="perceptual_loss")]) is None
    assert "DreamSim" in training_block_reason([*flux, GraphNode(id="pl", type="perceptual_loss", params={"backbone": "DreamSim"})])
    guided = GraphNode(id="ds", type="dataset_loader", params={"guide_mode": "same_name_folder"})
    assert training_block_reason([*flux, guided]) is None
    anchors = GraphNode(id="ds", type="dataset_loader", params={"guide_mode": "first_last_video_frames"})
    assert "guide" in training_block_reason([*flux, anchors])
    fl2va = [GraphNode(id="dit", type="dit_model", params={"architecture": "MiniMax-H3-Video-FL2VA"}), flux[1]]
    assert training_block_reason([*fl2va, anchors]) is None
    wrong = GraphNode(id="te", type="text_encoder", params={"encoder_arch": "Qwen3-VL (Layer 50 · 5120d · MiniMax-H3)"})
    assert "text encoder preset" in training_block_reason([*flux, wrong])
    nine = [GraphNode(id="dit", type="dit_model", params={"architecture": "FLUX.2 Klein (9B Base)"}), flux[1]]
    assert training_block_reason(nine) is None
    assert training_block_reason([GraphNode(id="dit", type="dit_model", params={"architecture": "Qwen-Image-2.1"}), flux[1]]) is None
    for arch in ("Wan2.1-T2V",):
        nodes = [
            GraphNode(id="dit", type="dit_model", params={"architecture": arch}),
            GraphNode(id="tr", type="trainer_engine", params={}),
        ]
        assert training_block_reason(nodes), arch
        nodes[1].params["simulation_mode"] = True
        assert training_block_reason(nodes) is None


def test_h3_templates_predefine_distillation_adapter_and_validate() -> None:
    import torch
    from latentflow.training.backends.minimax_h3_video import MiniMaxH3VideoBackend

    expected = {
        "01_h3_image_lora.json": "ostris/minimax_h3_training_adapter/minimax_h3_image_training_adapter_v1.safetensors",
        "02_h3_image_vlm_rl.json": "ostris/minimax_h3_training_adapter/minimax_h3_image_training_adapter_v1.safetensors",
        "07_minimax_h3_full_ft_sampler.json": "ostris/minimax_h3_training_adapter/minimax_h3_image_training_adapter_v1.safetensors",
        "09_h3_video_ref2va_guide_lora.json": "ostris/minimax_h3_training_adapter/minimax_h3_ref2va_training_adapter_v3.safetensors",
        "10_h3_video_fl2va_anchor_lora.json": "ostris/minimax_h3_training_adapter/minimax_h3_training_adapter_v3.safetensors",
        "15_h3_image_multiref_edit_lora.json": "ostris/minimax_h3_training_adapter/minimax_h3_image_training_adapter_v1.safetensors",
    }
    templates_dir = Path(__file__).resolve().parents[2] / "templates"
    for fname, adapter_path in expected.items():
        raw = json.loads((templates_dir / fname).read_text(encoding="utf-8"))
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
        assert res.valid, f"Template {fname} failed validation: {res.issues}"
        mismatches = [i.message for i in res.issues if "mismatch" in i.message.lower()]
        assert not mismatches, f"Template {fname} had tensor mismatches: {mismatches}"

        loras = [n for n in payload.nodes if n.type == "lora_adapter"]
        dits = [n for n in payload.nodes if n.type == "dit_model"]
        assert loras and dits, f"Template {fname} missing lora_adapter or dit_model"
        assert loras[0].params.get("distillation_adapter_path") == adapter_path
        assert float(loras[0].params.get("distillation_adapter_weight", 0.0)) == 1.0
        assert any(
            e.source == loras[0].id and e.target == dits[0].id and e.target_handle == "lora"
            for e in payload.edges
        ), f"Template {fname} missing lora->dit_model edge"

    assert MiniMaxH3VideoBackend({"architecture": "MiniMax-H3-Video-Ref2VA"}, torch.device("cpu")).default_assistant.endswith(
        "minimax_h3_ref2va_training_adapter_v3.safetensors"
    )
    assert MiniMaxH3VideoBackend({"architecture": "MiniMax-H3-Video-FL2VA"}, torch.device("cpu")).default_assistant.endswith(
        "minimax_h3_training_adapter_v3.safetensors"
    )
