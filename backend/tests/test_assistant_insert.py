import asyncio
import json
from pathlib import Path

import pytest

import latentflow.nodes  # noqa: F401
from latentflow.assistant.tools import workflows
from latentflow.assistant.tools.edits import insert_nodes
from latentflow.assistant.tools.guides import read_guide

TEMPLATE = Path(__file__).resolve().parents[2] / "templates" / "01_h3_image_lora.json"


def _graph():
    data = json.loads(TEMPLATE.read_text())
    return workflows._graph(data["name"], data["nodes"], data["edges"])


def test_a_node_goes_on_the_wire_after_the_dataset() -> None:
    graph = _graph()
    loader = next(n["id"] for n in graph["nodes"] if n["type"] == "dataset_loader")
    before = [(e["target"], e["target_handle"]) for e in graph["edges"] if e["source"] == loader and e["source_handle"] == "media"]
    out = insert_nodes(graph, [{"type": "image_add_noise", "after": loader, "output": "media", "params": {"amount": 0.05}}])
    wires = [(e["source"], e["source_handle"], e["target"], e["target_handle"]) for e in out["edges"]]
    assert (loader, "media", "image_add_noise_1", "media") in wires
    assert all(("image_add_noise_1", "media", t, h) in wires for t, h in before)
    assert next(n for n in out["nodes"] if n["id"] == "image_add_noise_1")["params"] == {"amount": 0.05}


def test_insert_refuses_what_cannot_fit() -> None:
    graph = _graph()
    with pytest.raises(RuntimeError, match="no node type"):
        insert_nodes(graph, [{"type": "not_a_node", "after": graph["nodes"][0]["id"]}])
    with pytest.raises(RuntimeError, match="no setting"):
        loader = next(n["id"] for n in graph["nodes"] if n["type"] == "dataset_loader")
        insert_nodes(graph, [{"type": "image_add_noise", "after": loader, "output": "media", "params": {"strength": 1}}])


def test_the_model_sees_what_each_choice_does_and_can_read_the_guides() -> None:
    adapter = asyncio.run(workflows.node_type("lora_adapter"))
    kinds = next(p for p in adapter["params"] if p["name"] == "adapter_type")["options"]
    assert "Kronecker" in kinds["LoKr"]
    assert "Preparing training data" in asyncio.run(read_guide("DATASETS"))
    assert "DATASETS" in asyncio.run(read_guide("nope"))["guides"]


def test_old_exchanges_go_first_when_the_context_is_small() -> None:
    from latentflow.assistant.conversation.store import fit

    talk = [{"role": "user", "content": "a" * 4000}, {"role": "assistant", "content": "b" * 4000},
            {"role": "user", "content": "now"}, {"role": "assistant", "content": "ok"}]
    assert fit(talk, 100000) == talk
    assert fit(talk, 1000) == talk[2:]
