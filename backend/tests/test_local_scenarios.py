import asyncio
import os
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from latentflow.core import GraphCompiler, GraphEdge, GraphNode, GraphPayload, NodeRegistry
from latentflow.engine import TrainingManager
from latentflow.main import app


# Optional real checkpoints; tests that need them are skipped when unset.
LOCAL_FLUX_KLEIN = Path(os.environ.get("LATENTFLOW_TEST_FLUX_KLEIN", "/nonexistent/flux2_klein.safetensors"))
LOCAL_DINOV3 = Path(os.environ.get("LATENTFLOW_TEST_DINOV3", "/nonexistent/dinov3.safetensors"))


def test_lora_vs_full_finetune_dynamic_visibility_and_validation():
    spec = NodeRegistry.get("lora_adapter").get_spec()
    params_by_name = {p.name: p for p in spec.params}

    # rank, alpha, target_modules must be hidden when adapter_type == "Full Fine-Tune"
    for p_name in ("rank", "alpha", "target_modules"):
        shown = params_by_name[p_name].visible_when["adapter_type"]
        assert {"LoRA", "DoRA", "LoKr", "LoHa"} <= set(shown) and "Full Fine-Tune" not in shown

    # ema_decay and freeze_layers_regex only visible in Full Fine-Tune
    assert params_by_name["ema_decay"].visible_when == {"adapter_type": ["Full Fine-Tune"]}
    assert params_by_name["freeze_layers_regex"].visible_when == {"adapter_type": ["Full Fine-Tune"]}

    client = TestClient(app)

    # Valid Full Fine-Tune
    ft_ok = client.post(
        "/api/node/validate",
        json={"node_type": "lora_adapter", "params": {"adapter_type": "Full Fine-Tune", "ema_decay": 0.999}},
    ).json()
    assert ft_ok["valid"] is True
    assert "rank/alpha disabled" in ft_ok["message"]

    # Invalid Full Fine-Tune EMA >= 1.0
    ft_bad = client.post(
        "/api/node/validate",
        json={"node_type": "lora_adapter", "params": {"adapter_type": "Full Fine-Tune", "ema_decay": 1.2}},
    ).json()
    assert ft_bad["valid"] is False

    # Invalid LoRA rank == 0
    lora_bad = client.post(
        "/api/node/validate",
        json={"node_type": "lora_adapter", "params": {"adapter_type": "LoRA", "rank": 0, "alpha": 16}},
    ).json()
    assert lora_bad["valid"] is False


@pytest.mark.skipif(not LOCAL_FLUX_KLEIN.exists(), reason="Local FLUX.2 Klein 9B checkpoint not present")
def test_local_flux2_klein_9b_checkpoint_validation():
    client = TestClient(app)
    res = client.post(
        "/api/node/validate",
        json={
            "node_type": "dit_model",
            "params": {
                "architecture": "FLUX.2 Klein (9B Base)",
                "model_source": "local_safetensors_or_folder",
                "local_model_path": str(LOCAL_FLUX_KLEIN),
                "quantization": "int8convrot",
                "offload_strategy": "block_swap_cpu",
            },
        },
    ).json()
    assert res["valid"] is True
    assert "flux-2-klein-base-9b.safetensors" in res["message"]
    assert "GB" in res["message"]


def test_e2e_flux_klein_multiloss_and_data_probe_execution():
    """End-to-end scenario: FLUX.2 Klein 9B + Bucket Planner + Multi-Loss (DINOv3 + MediaPipe) + Data Probe."""
    graph = GraphPayload(
        name="Local FLUX.2 Klein 9B Multi-Loss Test",
        modality="mixed",
        nodes=[
            GraphNode(id="gpu", type="gpu_device", params={"gpu_ids": "cuda:0"}),
            GraphNode(id="ds", type="dataset_loader", params={"modality": "mixed", "resolution": "custom", "custom_width": 1024, "custom_height": 768}),
            GraphNode(id="bkt", type="bucket_planner", params={"enable_resolution_buckets": True, "enable_temporal_buckets": True}),
            GraphNode(id="vae", type="vae_encoder", params={"vae_type": "FLUX.2 16ch VAE"}),
            GraphNode(id="lora", type="lora_adapter", params={"adapter_type": "LoRA", "rank": 32, "alpha": 32}),
            GraphNode(
                id="dit",
                type="dit_model",
                params={
                    "architecture": "FLUX.2 Klein (9B Base)",
                    "model_source": "local_safetensors_or_folder",
                    "local_model_path": str(LOCAL_FLUX_KLEIN),
                    "quantization": "int8convrot",
                },
            ),
            GraphNode(id="loss_fm", type="custom_loss", params={"formula": "0.85 * mse(pred, target) + 0.15 * l1(pred, target)"}),
            GraphNode(id="loss_dino", type="perceptual_loss", params={"backbone": "DINOv3-ViT-B/16", "weight_schedule": "linear_warmup", "loss_weight": 0.25}),
            GraphNode(id="loss_face", type="facial_pose_loss", params={"detector": "mediapipe_facemesh", "weight_schedule": "step_gate", "start_step": 2, "loss_weight": 0.2}),
            GraphNode(id="mixer", type="loss_mixer", params={"strategy": "weighted_sum"}),
            GraphNode(id="probe", type="data_preview", params={"display_mode": "auto_by_type"}),
            GraphNode(id="opt", type="optimizer", params={"optimizer_type": "Automagic"}),
            GraphNode(id="tr", type="trainer_engine", params={"max_steps": 5, "sample_every": 2, "simulation_mode": True}),
            GraphNode(id="met", type="metrics_monitor", params={"log_backend": "local_ui"}),
        ],
        edges=[
            GraphEdge(id="e1", source="ds", source_handle="media", target="bkt", target_handle="media"),
            GraphEdge(id="e2", source="bkt", source_handle="media", target="vae", target_handle="media"),
            GraphEdge(id="e3", source="vae", source_handle="latent", target="dit", target_handle="latent"),
            GraphEdge(id="e4", source="lora", source_handle="lora", target="dit", target_handle="lora"),
            GraphEdge(id="e5", source="gpu", source_handle="device", target="dit", target_handle="device"),
            GraphEdge(id="e6", source="dit", source_handle="prediction", target="loss_fm", target_handle="prediction"),
            GraphEdge(id="e7", source="vae", source_handle="latent", target="loss_fm", target_handle="target_latent"),
            GraphEdge(id="e8", source="dit", source_handle="prediction", target="loss_dino", target_handle="prediction"),
            GraphEdge(id="e9", source="vae", source_handle="latent", target="loss_dino", target_handle="target_latent"),
            GraphEdge(id="e10", source="dit", source_handle="prediction", target="loss_face", target_handle="prediction"),
            GraphEdge(id="e11", source="vae", source_handle="latent", target="loss_face", target_handle="target_latent"),
            GraphEdge(id="e12", source="loss_fm", source_handle="loss", target="mixer", target_handle="loss_1"),
            GraphEdge(id="e13", source="loss_dino", source_handle="loss", target="mixer", target_handle="loss_2"),
            GraphEdge(id="e14", source="loss_face", source_handle="loss", target="mixer", target_handle="loss_3"),
            GraphEdge(id="e15", source="dit", source_handle="prediction", target="probe", target_handle="data"),
            GraphEdge(id="e16", source="dit", source_handle="model", target="opt", target_handle="model"),
            GraphEdge(id="e17", source="mixer", source_handle="loss", target="tr", target_handle="loss"),
            GraphEdge(id="e18", source="opt", source_handle="optimizer", target="tr", target_handle="optimizer"),
            GraphEdge(id="e19", source="tr", source_handle="metrics", target="met", target_handle="metrics"),
        ],
    )

    plan = GraphCompiler.compile(graph)
    assert len(plan.execution_order) == 14

    events: list[dict] = []

    async def _run():
        mgr = TrainingManager()

        async def capture(ev: dict):
            events.append(ev)

        mgr.add_listener(capture)
        await mgr.start(plan)
        if mgr._active_task:
            await mgr._active_task

    asyncio.run(_run())

    types = [e["type"] for e in events]
    assert "run_started" in types
    assert "run_completed" in types
    step_events = [e for e in events if e["type"] == "step_metrics"]
    assert len(step_events) == 5

    # Auxiliary losses are not evaluated yet, so none may be reported with invented values
    assert set(step_events[0]["loss_breakdown"]) == {"total"}
    assert step_events[-1]["per_node"]["loss_dino"]["primary_value"] == "not executed"


def test_e2e_minimax_h3_full_finetune_scenario():
    """End-to-end scenario: MiniMax-H3-Image Full Fine-Tune with Muon optimizer and VAE Decoder."""
    graph = GraphPayload(
        name="MiniMax-H3-Image Full Fine-Tune",
        modality="image",
        nodes=[
            GraphNode(id="ds", type="dataset_loader", params={"modality": "image", "caption_mode": "same_name_txt"}),
            GraphNode(id="te", type="text_encoder", params={"encoder_arch": "Qwen3-VL (MiniMax-H3, Layer 50)"}),
            GraphNode(id="vae", type="vae_encoder", params={"vae_type": "MiniMax-H3 Image VAE (24ch 16x CNN/ViT)"}),
            GraphNode(id="ft", type="lora_adapter", params={"adapter_type": "Full Fine-Tune", "ema_decay": 0.999}),
            GraphNode(id="dit", type="dit_model", params={"architecture": "MiniMax-H3-Image (Hailuo 33B DiT)", "quantization": "fp8_e4m3"}),
            GraphNode(id="dec", type="vae_decoder", params={"vae_type": "MiniMax-H3 Image VAE (24ch 16x CNN/ViT)", "decode_every_n_steps": 1}),
            GraphNode(id="loss", type="custom_loss", params={"formula": "mse(pred, target)"}),
            GraphNode(id="opt", type="optimizer", params={"optimizer_type": "Muon", "ns_steps": 5}),
            GraphNode(id="tr", type="trainer_engine", params={"max_steps": 3}),
        ],
        edges=[
            GraphEdge(id="h1", source="ds", source_handle="text", target="te", target_handle="text"),
            GraphEdge(id="h2", source="ds", source_handle="media", target="vae", target_handle="media"),
            GraphEdge(id="h3", source="te", source_handle="conditioning", target="dit", target_handle="conditioning"),
            GraphEdge(id="h4", source="vae", source_handle="latent", target="dit", target_handle="latent"),
            GraphEdge(id="h5", source="ft", source_handle="lora", target="dit", target_handle="lora"),
            GraphEdge(id="h6", source="dit", source_handle="prediction", target="dec", target_handle="prediction"),
            GraphEdge(id="h7", source="dit", source_handle="prediction", target="loss", target_handle="prediction"),
            GraphEdge(id="h8", source="vae", source_handle="latent", target="loss", target_handle="target_latent"),
            GraphEdge(id="h9", source="dit", source_handle="model", target="opt", target_handle="model"),
            GraphEdge(id="h10", source="loss", source_handle="loss", target="tr", target_handle="loss"),
            GraphEdge(id="h11", source="opt", source_handle="optimizer", target="tr", target_handle="optimizer"),
        ],
    )
    res = GraphCompiler.validate(graph)
    assert res.valid is True
    assert len(res.issues) == 0
