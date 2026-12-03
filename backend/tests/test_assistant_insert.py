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


def test_a_branch_makes_the_references_from_the_targets() -> None:
    from latentflow.assistant.tools.edits import rewire

    graph = _graph()
    out = rewire(graph, [{"id": "gray", "type": "image_grayscale"}, {"id": "pair", "type": "dataset_pair"}],
                 [{"source": "ds_h3", "source_handle": "media", "target": "pair", "target_handle": "media"},
                  {"source": "ds_h3", "source_handle": "media", "target": "gray", "target_handle": "media"},
                  {"source": "gray", "source_handle": "media", "target": "pair", "target_handle": "guide"},
                  {"source": "pair", "source_handle": "media", "target": "aug_h3", "target_handle": "media"}],
                 [{"source": "ds_h3", "source_handle": "media", "target": "aug_h3", "target_handle": "media"}])
    wires = {(e["source"], e["source_handle"], e["target"], e["target_handle"]) for e in out["edges"]}
    assert ("gray", "media", "pair", "guide") in wires and ("pair", "media", "aug_h3", "media") in wires
    assert ("ds_h3", "media", "aug_h3", "media") not in wires
    with pytest.raises(RuntimeError, match="has no input"):
        rewire(graph, [], [{"source": "ds_h3", "source_handle": "media", "target": "aug_h3", "target_handle": "nope"}], [])


def test_a_local_model_cannot_invent_the_rest_of_the_conversation() -> None:
    from latentflow.assistant.providers.local import parse

    runaway = ("Vou verificar o dataset.\n```tool\n{\"name\": \"find_data\", \"arguments\": {\"words\": \"HeadSwap\"}}\n```\n"
               "\nuser\n\nassistant\n<think>\n\n</think>\n\nPerfeito! O workflow foi criado com sucesso.")
    reply = parse(runaway)
    assert [c.name for c in reply.calls] == ["find_data"] and "criado" not in reply.text
    plain = parse("Pronto.\nuser\nobrigado\nassistant\nde nada")
    assert plain.text == "Pronto." and not plain.calls


def test_dotted_changes_and_unplaced_inserts_are_understood() -> None:
    import asyncio

    from latentflow.assistant.tools.edits import apply_changes

    graph = _graph()
    out = apply_changes(graph, {"ds_h3.params.source_uri": "./x", "lora_h3.adapter_type": "LoKr"}, [])
    nodes = {n["id"]: n for n in out["nodes"]}
    assert nodes["ds_h3"]["params"]["source_uri"] == "./x" and nodes["lora_h3"]["params"]["adapter_type"] == "LoKr"
    made = asyncio.run(workflows._changed(graph, {}, [], False, insert=[{"id": "gray", "type": "image_grayscale"}],
                                          connect=[{"source": "ds_h3", "source_handle": "media", "target": "gray", "target_handle": "media"}]))
    assert any(n["id"] == "gray" for n in made["nodes"])


def test_the_reasoning_of_a_thinking_model_is_not_the_reply() -> None:
    from latentflow.assistant.providers.local import parse

    reply = parse("<think>The person wants a gray reference. Use dataset_pair.</think>\nVou montar.\n```tool\n"
                  "{\"name\": \"list_templates\", \"arguments\": {}}\n```")
    assert reply.text == "Vou montar." and [c.name for c in reply.calls] == ["list_templates"]
    assert parse("Vou montar.</think>Pronto.").text == "Pronto."  # a template that opens the block itself
    assert parse("<think>still thinking when the limit came").text == ""


def test_a_wire_may_name_a_node_by_its_type_when_it_is_the_only_one() -> None:
    from latentflow.assistant.tools.edits import rewire

    out = rewire(_graph(), [{"type": "image_grayscale"}],
                 [{"source": "dataset_loader", "source_handle": "media", "target": "image_grayscale", "target_handle": "media"}], [])
    assert ("ds_h3", "image_grayscale_1") in {(e["source"], e["target"]) for e in out["edges"]}


def test_an_unused_pair_builder_is_reported() -> None:
    from latentflow.core.compiler import GraphCompiler
    from latentflow.core.types import GraphPayload
    from latentflow.assistant.tools.edits import rewire

    graph = rewire(_graph(), [{"id": "gray", "type": "image_grayscale"}, {"id": "pair", "type": "dataset_pair"}],
                   [{"source": "ds_h3", "source_handle": "media", "target": "pair", "target_handle": "media"},
                    {"source": "ds_h3", "source_handle": "media", "target": "gray", "target_handle": "media"},
                    {"source": "gray", "source_handle": "media", "target": "pair", "target_handle": "guide"}], [])
    result = GraphCompiler.validate(GraphPayload(**graph))
    assert any(i.code == "pairs_unused" for i in result.issues)
