"""Grounded referring segmentation built from generic nodes: specs, adapter, losses, metrics, data, template."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import latentflow.nodes  # noqa: F401
from latentflow.core.compiler import GraphCompiler
from latentflow.core.registry import NodeRegistry
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload
from latentflow.models.common.grounding_prompt_adapter import GroundingPromptAdapter
from latentflow.training.segmentation import data as seg_data
from latentflow.training.segmentation.losses import match_query, referring_loss
from latentflow.training.segmentation.metrics import SegMetrics

TEMPLATE = Path(__file__).resolve().parents[2] / "templates" / "43_vlm_grounded_referring_segmentation.json"


def _specs():
    return {s.type: s for s in NodeRegistry.list_specs()}


def test_generic_nodes_and_options_exist() -> None:
    specs = _specs()
    assert {"segmentation_model", "segmentation_loss"} <= set(specs)
    params = lambda t: {p.name: p for p in specs[t].params}
    assert "grounding_heads" in params("text_encoder")["readout_mode"].options
    assert params("text_encoder")["readout_mode"].default == "hidden_states"  # old graphs unchanged
    assert "grounding_prompt_tokens" in params("tensor_adapter")["adapter_kind"].options
    assert params("tensor_adapter")["adapter_kind"].default == "mlp_connector"
    assert "referring_annotations" in params("dataset_loader")["data_format"].options
    assert "referring_annotations" not in params("dataset_loader")["source_type"].options  # a format, not a place
    assert params("dataset_loader")["data_format"].default == "media_captions"
    assert params("dataset_loader")["source_type"].default == "local_folder"


def test_adapter_tokens_dense_prior_zero_init_and_gradients() -> None:
    torch.manual_seed(0)
    adapter = GroundingPromptAdapter(d_molmo=32, d_sam=16, n_query_tokens=3, hidden=24, token_rms=1.0)
    feat, pos = torch.randn(1, 16, 9, 9), torch.randn(1, 16, 9, 9)
    inst = {"query": torch.randn(32), "point_query": torch.randn(32), "prior": torch.rand(9, 9), "presence": torch.tensor(0.9)}
    prompt, dense = adapter([inst, inst], feat, pos)
    assert prompt.shape == (2 * 4, 1, 16)
    assert dense.shape == (1, 16, 9, 9) and torch.count_nonzero(dense) == 0  # untrained: SAM's image side unchanged
    (prompt.sum() + dense.sum()).backward()
    assert adapter.query_proj[1].weight.grad is not None and adapter.dense[-1].weight.grad is not None


def test_loss_matches_best_query_and_handles_absent_referent() -> None:
    target = torch.zeros(8, 8, dtype=torch.bool)
    target[2:6, 2:6] = True
    masks = torch.full((3, 8, 8), -5.0)
    masks[1][target] = 5.0
    logits = torch.zeros(3, requires_grad=True)
    assert match_query(masks, logits, target) == 1
    loss, parts = referring_loss(logits, masks, torch.tensor(0.0), target)
    assert {"mask", "score", "presence"} <= set(parts) and loss.item() > 0
    loss.backward()
    assert logits.grad[1] < 0 and logits.grad[0] > 0  # matched query pushed up, others down
    neg, parts = referring_loss(torch.zeros(3), masks, torch.tensor(0.0), None)
    assert "mask" not in parts and neg.item() > 0


def test_metrics_ciou_miou_and_no_target() -> None:
    m = SegMetrics()
    gt = np.zeros((4, 4), bool)
    gt[:2] = True
    assert m.add(gt.copy(), gt) == 1.0
    assert m.add(np.zeros((4, 4), bool), gt) == 0.0
    m.add(np.zeros((4, 4), bool), None)
    s = m.summary()
    assert s["cIoU"] == pytest.approx(0.5) and s["mIoU"] == pytest.approx(0.5) and s["no_target_acc"] == 1.0


def test_records_from_refcoco_table_and_rasterize(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    folder = tmp_path / "refcoco" / "data"
    folder.mkdir(parents=True)
    row = {
        "raw_anns": json.dumps({"segmentation": [[1, 1, 7, 1, 7, 7, 1, 7]]}),
        "raw_image_info": json.dumps({"file_name": "a.jpg", "width": 8, "height": 8}),
        "sentences": str([{"sent": "the square", "raw": "The square"}]),
        "category_id": "1",
        "ref_id": "0",
    }
    pq.write_table(pa.Table.from_pylist([row]), folder / "train-00000.parquet")
    recs = seg_data.load_refcoco_records(tmp_path, ["refcoco"], ["train"])
    assert len(recs) == 1 and recs[0].sentences == ["the square"]
    mask = seg_data.rasterize(recs[0].polygons, 8, 8, 4, 4)
    assert mask.shape == (4, 4) and mask[1:3, 1:3].all()


def test_template_validates() -> None:
    raw = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    payload = GraphPayload(
        name=raw["name"],
        modality=raw["modality"],
        nodes=[GraphNode(**n) for n in raw["nodes"]],
        edges=[GraphEdge(id=e["id"], source=e["source"], source_handle=e["sourceHandle"], target=e["target"],
                         target_handle=e["targetHandle"]) for e in raw["edges"]],
    )
    res = GraphCompiler.validate(payload)
    errors = [i for i in getattr(res, "issues", []) if getattr(i, "level", "") == "error"]
    assert not errors, errors


def test_workflow_config_reads_generic_nodes(tmp_path: Path) -> None:
    from latentflow.engine.grounded_segmentation_workflow import collect_config, is_grounded_segmentation_graph

    raw = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    plan = GraphCompiler.compile(GraphPayload(
        name=raw["name"], modality=raw["modality"], nodes=[GraphNode(**n) for n in raw["nodes"]],
        edges=[GraphEdge(id=e["id"], source=e["source"], source_handle=e["sourceHandle"], target=e["target"],
                         target_handle=e["targetHandle"]) for e in raw["edges"]],
    ))
    assert is_grounded_segmentation_graph(plan.nodes_by_id.values())
    cfg = collect_config(plan, tmp_path)
    assert cfg["molmo_path"] == "allenai/Molmo3-4B" and cfg["batch_size"] == 8 and cfg["prompt_tokens"] == 4
    assert cfg["annotations_source"] == "huggingface" and cfg["annotations_root"] is None
    assert cfg["out_path"] == tmp_path / "workspace/runs/grounded_prompt_adapter.safetensors"


def test_training_gate_lets_segmentation_graphs_train_and_still_blocks_others() -> None:
    from latentflow.engine.training_gate import training_block_reason

    raw = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    nodes = [GraphNode(**n) for n in raw["nodes"]]
    assert training_block_reason(nodes) is None
    assert training_block_reason([n for n in nodes if n.type != "segmentation_model"]) is not None


def test_loss_breakdown_has_the_dock_shape() -> None:
    from latentflow.engine.grounded_segmentation_workflow import loss_breakdown

    out = loss_breakdown({"mask": 0.5, "presence": 0.2}, {"mask_weight": 2.0, "presence_weight": 0.5})
    for term in out.values():
        assert set(term) == {"label", "color", "raw", "weight", "weighted"}
        assert all(isinstance(term[k], float) for k in ("raw", "weight", "weighted"))
    assert out["mask"]["weighted"] == 1.0 and out["presence"]["weighted"] == 0.1


def test_stages_pulse_the_segmentation_nodes_and_timings_become_cards() -> None:
    from latentflow.engine.grounded_segmentation_workflow import _timing_cards
    from latentflow.training.stages import resolve_stage_node

    raw = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    plan = GraphCompiler.compile(GraphPayload(
        name=raw["name"], modality=raw["modality"], nodes=[GraphNode(**n) for n in raw["nodes"]],
        edges=[GraphEdge(id=e["id"], source=e["source"], source_handle=e["sourceHandle"], target=e["target"],
                         target_handle=e["targetHandle"]) for e in raw["edges"]],
    ))
    expected = {"load_data": "ds", "encode_text": "vlm", "encode_image": "seg", "adapt": "adapter", "forward": "seg",
                "loss": "loss", "backward": "adapter", "optimize": "opt", "validate": "trainer"}
    assert {stage: resolve_stage_node(plan, stage) for stage in expected} == expected
    cards = _timing_cards({"vlm": 800.0, "seg": 400.0, "loss": 5.0, "opt": 3.0}, plan, "loss", 8)
    assert cards["vlm"]["primary_value"] == "100 ms" and cards["opt"]["primary_value"] == "3 ms" and "loss" not in cards


def test_annotation_repos_parse_comma_separated_ids() -> None:
    from latentflow.engine.dataset_sources import annotation_repos

    assert annotation_repos("jxu124/refcoco, hf://jxu124/refcocog") == ["jxu124/refcoco", "jxu124/refcocog"]
    with pytest.raises(RuntimeError):
        annotation_repos("not-a-repo")
