from __future__ import annotations

import latentflow.nodes  # Register node specs when this test module runs independently.

import asyncio
from pathlib import Path

import torch
from safetensors.torch import load_file

from latentflow.core.compiler import GraphCompiler
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload
from latentflow.engine.platos_key_engine import evaluate_key, fit_procrustes_key, fit_ridge_key
from latentflow.engine.runner import TrainingManager


def test_platos_key_procrustes_and_ridge_solvers() -> None:
    gen = torch.Generator().manual_seed(123)
    x_donor = torch.randn(128, 32, generator=gen)
    q, _ = torch.linalg.qr(torch.randn(64, 32, generator=gen))
    x_target = (x_donor @ q.T) * 1.7 + 0.3

    pk = fit_procrustes_key(x_donor[:100], x_target[:100], save_dtype=torch.float32)
    ev = evaluate_key(pk, x_donor[100:], x_target[100:])
    assert ev["cosine_sim"] > 0.999
    assert ev["r2"] > 0.999

    rk = fit_ridge_key(x_donor[:100], x_target[:100], ridge_lambda=1e-2, norm_variance=True, save_dtype=torch.float32)
    ev_r = evaluate_key(rk, x_donor[100:], x_target[100:])
    assert ev_r["cosine_sim"] > 0.999
    assert ev_r["r2"] > 0.999


def test_platos_key_graph_end_to_end_exports_safetensors(tmp_path: Path) -> None:
    out_key = tmp_path / "test_platos_key.safetensors"
    graph = GraphPayload(
        name="Plato's Key E2E Test",
        tab_id="tab_pk_test",
        modality="text",
        nodes=[
            GraphNode(id="ds", type="dataset_loader", params={"modality": "text", "source_type": "local_folder", "source_uri": ""}),
            GraphNode(id="donor", type="text_encoder", params={"encoder_arch": "Qwen3-4B (2560d · FLUX.2-Klein-4B)"}),
            GraphNode(id="target", type="text_encoder", params={"encoder_arch": "Qwen3-VL (Layer 50 · 5376d · MiniMax-H3)"}),
            GraphNode(id="lora", type="lora_adapter", params={"adapter_type": "LoRA", "rank": 8, "alpha": 8}),
            GraphNode(
                id="pk",
                type="platos_key",
                params={
                    "solver": "ridge_norm",
                    "alignment_mode": "auto",
                    "ridge_lambda": 5.0,
                    "max_prompts": 16,
                    "allow_synthetic_calibration": True,
                    "output_path": str(out_key),
                },
            ),
        ],
        edges=[
            GraphEdge(id="e1", source="ds", source_handle="text", target="donor", target_handle="text"),
            GraphEdge(id="e2", source="ds", source_handle="text", target="target", target_handle="text"),
            GraphEdge(id="e3", source="ds", source_handle="text", target="pk", target_handle="text"),
            GraphEdge(id="e4", source="donor", source_handle="conditioning", target="pk", target_handle="donor_encoder"),
            GraphEdge(id="e5", source="target", source_handle="conditioning", target="pk", target_handle="target_encoder"),
            GraphEdge(id="e6", source="lora", source_handle="lora", target="pk", target_handle="lora"),
        ],
    )

    plan = GraphCompiler.compile(graph)
    mgr = TrainingManager()

    async def _run() -> None:
        await mgr.start(plan, tab_id="tab_pk_test")
        sess = mgr._sessions["tab_pk_test"]
        assert sess.task is not None
        await sess.task
        assert sess.status == "completed"
        assert len(sess.metrics) >= 1

    asyncio.run(_run())
    assert out_key.is_file(), f"Expected calibrated Plato's Key at {out_key}"
    tensors = load_file(str(out_key))
    assert set(tensors.keys()) == {"R", "scale", "donor_mean", "target_mean"}


def test_ridge_max_target_norm_filters_attention_sink_outliers() -> None:
    torch.manual_seed(0)
    xd = torch.randn(200, 16)
    true_w = torch.randn(16, 16)
    xt = xd @ true_w
    xd_val, xt_val = xd[160:], xt[160:]
    xd_fit, xt_fit = xd[:160].clone(), xt[:160].clone()
    # Inject token-0 style extreme attention-sink outliers (norm ~16,000)
    xt_fit[0] = torch.full((16,), 4000.0)
    xt_fit[1] = torch.full((16,), -4000.0)

    dirty = fit_ridge_key(xd_fit, xt_fit, ridge_lambda=1e-2, norm_variance=False)
    clean = fit_ridge_key(xd_fit, xt_fit, ridge_lambda=1e-2, norm_variance=False, max_target_norm=1000.0)
    dirty_eval = evaluate_key(dirty, xd_val, xt_val)
    clean_eval = evaluate_key(clean, xd_val, xt_val)
    assert clean.metadata.get("filtered_sink_outliers") == "2"
    assert clean_eval["r2"] > 0.99
    assert clean_eval["r2"] > dirty_eval["r2"] + 0.5
