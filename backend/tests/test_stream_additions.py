"""Nodes that attach a guide or reference show the pair themselves; every other workflow keeps its cards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from latentflow.core.types import CompiledPlan, GraphEdge, GraphNode
from latentflow.streams import STREAMS
from latentflow.training.telemetry import SampleInfo, node_cards, reference_makers

TEMPLATES = sorted((Path(__file__).resolve().parents[2] / "templates").glob("*.json"))
SAMPLE = SampleInfo(name="a.mp4", path="a.mp4", caption="c", thumbnail="TARGET", latent_shape="", text_shape="",
                    guide_thumbnail="GUIDE", guide_items=({"src": "GUIDE"},))


def _plan(nodes: list[tuple[str, str]], edges: list[tuple[str, str, str]], bypassed: tuple[str, ...] = ()) -> CompiledPlan:
    return CompiledPlan(workflow_name="w", modality="video", execution_order=[i for i, _ in nodes],
                        nodes_by_id={i: GraphNode(id=i, type=t, bypassed=i in bypassed) for i, t in nodes},
                        edges=[GraphEdge(id=str(n), source=a, source_handle="media", target=b, target_handle=h)
                               for n, (a, b, h) in enumerate(edges)])


def _cards(plan: CompiledPlan) -> dict:
    return node_cards(plan, SAMPLE, images=3, loss=0.1, grad_norm=0.1, lr=1e-4, vram_mb=1, step_ms=1.0, load_ms=0.0, stage_ms={})


def test_the_node_that_makes_the_guide_shows_the_pair() -> None:
    cards = _cards(_plan([("ds", "dataset_loader"), ("cut", "video_trim"), ("melt", "video_melt_detail"), ("vae", "vae_encoder")],
                         [("ds", "cut", "media"), ("cut", "melt", "media"), ("melt", "vae", "media")]))
    assert cards["ds"]["preview_image"] == "TARGET" and "guide_items" not in cards["ds"] and cards["ds"]["primary_value"] == "3"
    assert cards["melt"]["guide_items"] and cards["melt"]["primary_label"] == "Training on"


def test_a_loader_of_guides_shows_the_guide() -> None:
    cards = _cards(_plan([("a", "dataset_loader"), ("b", "dataset_loader"), ("pair", "dataset_pair")],
                         [("a", "pair", "media"), ("b", "pair", "guide")]))
    assert cards["a"]["preview_image"] == "TARGET" and cards["b"]["preview_image"] == "GUIDE"


def test_a_bypassed_maker_changes_nothing() -> None:
    cards = _cards(_plan([("ds", "dataset_loader"), ("melt", "video_melt_detail")], [("ds", "melt", "media")], bypassed=("melt",)))
    assert cards["ds"]["guide_items"] and "melt" not in cards


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.stem)
def test_templates_without_a_maker_keep_their_loader_card(path: Path) -> None:
    body = json.loads(path.read_text(encoding="utf-8"))
    plan = _plan([(n["id"], n["type"]) for n in body["nodes"]],
                 [(e["source"], e["target"], e.get("targetHandle") or e.get("target_handle") or "") for e in body["edges"]])
    makers, feeders = reference_makers(plan)
    assert bool(makers) == any(STREAMS[n["type"]].adds for n in body["nodes"] if n["type"] in STREAMS)
    for node_id, card in _cards(plan).items():
        if plan.nodes_by_id[node_id].type == "dataset_loader" and node_id not in feeders:
            assert card["primary_label"] == "Training on" and card["preview_image"] == "TARGET" and card["guide_items"]
