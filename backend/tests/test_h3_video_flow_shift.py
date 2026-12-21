"""MiniMax-H3 Video trainings allow any flow_shift without validation warnings; the recommendation lives in the tooltip."""

import json
from pathlib import Path

import latentflow.nodes  # noqa: F401
from latentflow.core.compiler import GraphCompiler
from latentflow.core.registry import NodeRegistry
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload

TEMPLATE = Path(__file__).resolve().parents[2] / "templates" / "09_h3_video_ref2va_guide_lora.json"


def _graph(shift=None, drop_scheduler=False):
    data = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    sched = [n for n in data["nodes"] if n["type"] == "noise_scheduler"][0]
    if drop_scheduler:
        data["nodes"] = [n for n in data["nodes"] if n["id"] != sched["id"]]
        data["edges"] = [e for e in data["edges"] if sched["id"] not in (e["source"], e["target"])]
    elif shift is not None:
        sched["params"]["flow_shift"] = shift
    nodes = [GraphNode(id=n["id"], type=n["type"], params=n.get("params", {})) for n in data["nodes"]]
    edges = [GraphEdge(id=e["id"], source=e["source"], source_handle=e["sourceHandle"], target=e["target"],
                       target_handle=e["targetHandle"]) for e in data["edges"]]
    return GraphPayload(name=data["name"], modality=data["modality"], nodes=nodes, edges=edges)


def _codes(graph):
    return [i for i in GraphCompiler.validate(graph).issues if i.code == "h3_video_flow_shift"]


def test_any_flow_shift_is_allowed_without_blocking_or_warning():
    for graph in (_graph(), _graph(shift=1), _graph(shift=3), _graph(drop_scheduler=True)):
        res = GraphCompiler.validate(graph)
        assert res.valid
        assert not _codes(graph)


def test_flow_shift_tooltip_mentions_h3_video_recommendation():
    spec = NodeRegistry.get("noise_scheduler").get_spec()
    param = next(p for p in spec.params if p.name == "flow_shift")
    assert "12" in (param.description or "")
    assert "H3 Video" in (param.description or "")
