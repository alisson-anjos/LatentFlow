from __future__ import annotations

from pathlib import Path

from latentflow.core import GraphCompiler, GraphEdge, GraphNode, GraphPayload
from latentflow.training.config import read_config, unwired_nodes


def _plan(wired: bool):
    nodes = [GraphNode(id="dit", type="dit_model"), GraphNode(id="smp", type="sample_generator", params={"test_prompts": "x"})]
    edges = [GraphEdge(id="e", source="dit", source_handle="model", target="smp", target_handle="model")] if wired else []
    return GraphCompiler.compile(GraphPayload(name="w", nodes=nodes, edges=edges))


def test_a_loose_sampler_is_ignored_and_a_wired_one_is_used(tmp_path: Path) -> None:
    loose, wired = _plan(False), _plan(True)
    assert read_config(loose, 1, 1e-4, "mse(pred, target)", tmp_path, "r").sampler == {}
    assert unwired_nodes(loose) == ["sample_generator"]
    assert read_config(wired, 1, 1e-4, "mse(pred, target)", tmp_path, "r").sampler == {"test_prompts": "x"}
    assert unwired_nodes(wired) == []


def test_the_samplers_own_interval_decides_when_to_sample(tmp_path: Path) -> None:
    nodes = [GraphNode(id="dit", type="dit_model"), GraphNode(id="smp", type="sample_generator", params={"sample_every_n_steps": 10}),
             GraphNode(id="tr", type="trainer_engine", params={"sample_every": 125})]
    edges = [GraphEdge(id="e", source="dit", source_handle="model", target="smp", target_handle="model")]
    config = read_config(GraphCompiler.compile(GraphPayload(name="s", nodes=nodes, edges=edges)), 500, 1e-4, "mse(pred, target)", tmp_path, "r")
    assert config.sample_every == 10 and config.preview_every == 125
