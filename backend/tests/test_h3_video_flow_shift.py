"""MiniMax-H3 Video trainings are warned when the timestep flow shift is far below the model's 12."""

import json
from pathlib import Path

from latentflow.core.compiler import GraphCompiler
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


def test_the_template_shift_of_12_is_quiet():
    assert not _codes(_graph())


def test_a_shift_of_1_is_warned_on_the_scheduler():
    issues = _codes(_graph(shift=1))
    assert len(issues) == 1 and issues[0].level == "warning" and issues[0].node_id
    assert "12" in issues[0].message


def test_no_scheduler_is_warned():
    assert len(_codes(_graph(drop_scheduler=True))) == 1
