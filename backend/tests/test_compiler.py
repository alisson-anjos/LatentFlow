import json
from pathlib import Path
import numpy as np
import pytest

import latentflow.nodes  # noqa: F401
import latentflow.models  # noqa: F401
from latentflow.core import (
    GraphCompiler,
    GraphEdge,
    GraphNode,
    GraphPayload,
    LossExpressionError,
    NodeRegistry,
    compile_loss_expression,
)
from latentflow.models import ModelRegistry


def test_one_wire_per_input_but_outputs_can_fan_out():
    nodes = [
        GraphNode(id="a", type="load_text"),
        GraphNode(id="b", type="load_text"),
        GraphNode(id="p", type="data_preview"),
        GraphNode(id="q", type="data_preview"),
    ]
    edges = [
        GraphEdge(id="a-p", source="a", source_handle="text", target="p", target_handle="data"),
        GraphEdge(id="a-q", source="a", source_handle="text", target="q", target_handle="data"),
        GraphEdge(id="b-p", source="b", source_handle="text", target="p", target_handle="data"),
    ]
    invalid = GraphCompiler.validate(GraphPayload(nodes=nodes, edges=edges))
    assert not invalid.valid
    assert any(issue.code == "input_already_connected" and issue.edge_id == "b-p" for issue in invalid.issues)
    edges[-1] = edges[-1].model_copy(update={"target_handle": "comparison"})
    assert GraphCompiler.validate(GraphPayload(nodes=nodes, edges=edges)).valid


def test_builtin_nodes_registered():
    types = set(NodeRegistry.all_types())
    assert {
        "dataset_loader",
        "dataset_augment",
        "dataset_filter",
        "bucket_planner",
        "latent_cache",
        "vlm_critic",
        "rl_objective",
        "text_encoder",
        "vae_encoder",
        "vae_decoder",
        "lora_adapter",
        "dit_model",
        "gpu_device",
        "custom_loss",
        "perceptual_loss",
        "facial_pose_loss",
        "loss_mixer",
        "optimizer",
        "lr_scheduler",
        "trainer_engine",
        "metrics_monitor",
        "sample_generator",
        "data_preview",
    }.issubset(types)


def test_model_adapters_registered():
    ids = set(ModelRegistry.all_ids())
    assert {"h3_image", "qwen_image_2_1", "flux_klein", "ltx_2_5"}.issubset(ids)
    h3 = ModelRegistry.get("h3_image")
    assert h3 is not None
    assert h3.descriptor.default_repo_id == "MiniMaxAI/MiniMax-H3-Image"
    assert h3.descriptor.capabilities.uses_external_text_encoder is True
    assert h3.descriptor.capabilities.uses_external_vae is True


def test_custom_loss_compiler_valid_and_unsafe():
    fn = compile_loss_expression("0.8 * mse(pred, target) + 0.2 * l1(pred, target)", backend="numpy")
    a = np.ones((4, 4), dtype=np.float32)
    b = np.zeros((4, 4), dtype=np.float32)
    val = fn(pred=a, target=b)
    assert pytest.approx(val, rel=1e-4) == 1.0

    with pytest.raises(LossExpressionError):
        compile_loss_expression("__import__('os').system('ls')", backend="numpy")


def test_all_json_templates_validate_cleanly():
    templates_dir = Path(__file__).resolve().parents[2] / "templates"
    files = sorted(templates_dir.glob("*.json"))
    assert len(files) >= 5
    for f in files:
        raw = json.loads(f.read_text(encoding="utf-8"))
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
        assert res.valid is True, f"Template {f.name} failed validation: {res.issues}"


def test_graph_compiler_detects_port_mismatch():
    bad_graph = GraphPayload(
        name="Bad",
        modality="image",
        nodes=[
            GraphNode(id="ds", type="dataset_loader"),
            GraphNode(id="vae", type="vae_encoder"),
        ],
        edges=[
            GraphEdge(id="bad", source="ds", source_handle="text", target="vae", target_handle="media"),
        ],
    )
    bad_res = GraphCompiler.validate(bad_graph)
    assert bad_res.valid is False
    assert any("Port mismatch" in i.message and i.node_id == "vae" for i in bad_res.issues)


def test_slice_upstream_runs_only_ancestors_up_to_target():
    graph = GraphPayload(
        name="Full",
        modality="image",
        nodes=[
            GraphNode(id="ds", type="dataset_loader"),
            GraphNode(id="vae", type="vae_encoder"),
            GraphNode(id="dit", type="dit_model"),
            GraphNode(id="loss", type="custom_loss"),
        ],
        edges=[
            GraphEdge(id="e1", source="ds", source_handle="media", target="vae", target_handle="media"),
            GraphEdge(id="e2", source="vae", source_handle="latent", target="dit", target_handle="latent"),
            GraphEdge(id="e3", source="dit", source_handle="prediction", target="loss", target_handle="prediction"),
        ],
    )
    sliced = GraphCompiler.slice_upstream(graph, "vae")
    assert {n.id for n in sliced.nodes} == {"ds", "vae"}
    assert len(sliced.edges) == 1
    assert sliced.edges[0].id == "e1"


def test_loss_formula_rejects_runaway_powers():
    import pytest
    from latentflow.core.loss_parser import LossExpressionError, compile_loss_expression

    for formula in ("mse(pred,target)**9**9**9", "(9**16)**16", "9**step"):
        with pytest.raises(LossExpressionError):
            compile_loss_expression(formula, backend="numpy")
    compile_loss_expression("mse(pred,target)**2", backend="numpy")


def test_partial_run_probes_non_media_output() -> None:
    import asyncio
    from latentflow.engine import TrainingManager

    graph = GraphPayload(
        name="probe-any",
        nodes=[GraphNode(id="g", type="gpu_device", params={"gpu_ids": "cpu"}), GraphNode(id="p", type="data_preview")],
        edges=[GraphEdge(id="e", source="g", source_handle="device", target="p", target_handle="data")],
    )

    async def _run() -> str:
        mgr = TrainingManager()
        await mgr.start(GraphCompiler.compile(graph), tab_id="probe_any")
        session = mgr._sessions["probe_any"]
        await session.task
        return session.status

    assert asyncio.run(_run()) == "completed"


def _h3_template():
    raw = json.loads((Path(__file__).parents[2] / "templates" / "09_h3_video_ref2va_guide_lora.json").read_text())
    nodes = [GraphNode(**n) for n in raw["nodes"]]
    edges = [GraphEdge(id=e["id"], source=e["source"], source_handle=e["sourceHandle"], target=e["target"],
                       target_handle=e["targetHandle"]) for e in raw["edges"]]
    return nodes, edges


def test_a_training_runs_only_what_is_wired_like_comfyui():
    nodes, edges = _h3_template()
    loader = next(n for n in nodes if n.type == "dataset_loader")
    stray = loader.model_copy(update={"id": "stray_loader", "params": {**loader.params, "source_uri": "/elsewhere"}})
    plan = GraphCompiler.compile(GraphPayload(nodes=[*nodes, stray], edges=edges))
    assert "stray_loader" not in plan.nodes_by_id and loader.id in plan.nodes_by_id
    issues = GraphCompiler.validate(GraphPayload(nodes=[*nodes, stray], edges=edges)).issues
    assert any(i.code == "node_not_connected" and i.node_id == "stray_loader" for i in issues)

    # the wired loader unplugged: the VAE Encoder it fed has no media, which is an error, not a hint
    unwired = [e for e in edges if e.source != loader.id]
    result = GraphCompiler.validate(GraphPayload(nodes=nodes, edges=unwired))
    assert not result.valid and any(i.code == "required_input_missing" for i in result.issues)


def test_every_node_needs_its_own_id():
    nodes, edges = _h3_template()
    twin = nodes[1].model_copy()
    result = GraphCompiler.validate(GraphPayload(nodes=[*nodes, twin], edges=edges))
    assert not result.valid and any(i.code == "duplicate_node_id" for i in result.issues)
