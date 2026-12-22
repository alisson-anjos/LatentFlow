import asyncio
import json
import runpy
from pathlib import Path

import pytest
import torch

import latentflow.nodes
from latentflow.core import GraphCompiler, GraphPayload
from latentflow.execution import ExecutionContext, execute_graph
from latentflow.training import corpus, language_metrics


def workflow(number):
    template = next((Path(__file__).parents[2] / "templates").glob(f"{number}_*.json"))
    graph = json.loads(template.read_text().replace("sourceHandle", "source_handle").replace("targetHandle", "target_handle"))
    return GraphPayload(nodes=graph["nodes"], edges=graph["edges"])


def run(graph, folder, events=None):
    async def log(*args):
        pass
    async def record(event):
        if events is not None and event["type"] == "step_metrics":
            events.append((event["step"], event["max_steps"]))
    return asyncio.run(execute_graph(ExecutionContext(GraphCompiler.compile(graph), folder, log, on_event=record)))


def test_tiny_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path = tmp_path / "stories.txt"
    path.write_text("A red fox\nA blue bird\nA green frog\nA green frog\n")
    graph = workflow(49)
    assert GraphCompiler.compile(graph).summary["steps"] == 50
    params = {n.id: n.params for n in graph.nodes}
    params["docs"]["path"] = str(path)
    params["stem"].update(hidden_size=64, vocab_size=512)
    params["head"]["vocab_size"] = params["bpe"]["vocab"] = 512
    params["blocks"].update(num_layers=1, num_heads=2, num_kv_heads=2)
    params["train"].update(steps=2, save_every=1, output_dir=str(tmp_path / "model"))
    params["eval"]["new_tokens"] = 2
    result = run(graph, tmp_path)
    assert result["eval"].values["metrics"]["perplexity"] > 0
    assert result["inspect"].values["metrics"]["decoded"] == "Once upon a time"
    assert (tmp_path / "model/tokenizer.json").exists()
    assert (tmp_path / "model/checkpoint_step_000001/tokenizer.json").exists()
    loaded = runpy.run_path(str(tmp_path / "model/model.py"))["load_model"](dtype=torch.float32)
    assert loaded.tokenizer.to_str() == result["bpe"].values["tokenizer"].to_str()
    assert len(result["split"].values["data"]) == 2


def test_cache(tmp_path):
    docs = ["abc", "á 🙂", "abc", "   "]
    split = corpus.split([{"text": s} for s in docs], "text", .5, 2)
    assert len(split.train) == len(split.validation) == 1 and split.train != split.validation
    tok = corpus.fit(docs[:2], 300)
    first = corpus.cache(docs, tok, 8, tmp_path, lambda: False)
    assert not first.reused and corpus.cache(docs, tok, 8, tmp_path, lambda: False).reused
    assert not corpus.cache(docs[:2], tok, 8, tmp_path, lambda: False).reused
    assert sum(len(w)-1 for w in first) == len(first.ids)-1
    assert first.batch(0, 2, "cpu").dtype == torch.long
    with pytest.raises(ValueError):
        language_metrics.compare({"evaluation_key":"x"}, {"evaluation_key":"y"})


@pytest.mark.parametrize("number", [50, 51])
def test_preference_and_benchmark_templates(tmp_path, monkeypatch, number):
    from test_language_workflow import tiny_model
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    tiny_model(tmp_path)
    graph = workflow(number)
    data = tmp_path / "rows.jsonl"
    row = (dict(prompt="hello", chosen="green", rejected="red") if number == 50 else
           dict(question="hello", choices=["red", "green"], answer=1))
    data.write_text(json.dumps(row) + "\n")
    for node in graph.nodes:
        if node.type == "llm_model":
            node.params["path"] = str(tmp_path)
        elif node.type == "llm_dataset_loader":
            node.params["path"] = str(data)
        elif node.type in ("llm_reward_model", "llm_ppo"):
            node.params["steps"] = 2
            if node.type == "llm_ppo":
                node.params["new_tokens"] = 3
    events = []
    results = run(graph, tmp_path, events)
    if number == 50:
        assert events == [(i, 4) for i in range(1, 5)]
        assert results["reward"].values["reward"].weight.norm() > 0
        assert (results["ppo"].values["model"].adapter / "adapter_model.safetensors").exists()
    else:
        assert results["delta"].values["metrics"]["accuracy"] == 0
