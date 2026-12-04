from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from latentflow.core import GraphCompiler, GraphEdge, GraphNode, GraphPayload
from latentflow.execution import ExecutionContext
from latentflow.execution.live import LiveGraph
from latentflow.training.data import collect_items
from PIL import Image


def test_data_nodes_report_to_the_ui_before_training(tmp_path: Path) -> None:
    Image.new("RGB", (64, 64), "red").save(tmp_path / "a.png")
    plan = GraphCompiler.compile(GraphPayload(name="t", nodes=[
        GraphNode(id="ds", type="dataset_loader", params={"source_type": "local_folder", "source_uri": str(tmp_path), "modality": "image"})], edges=[]))
    events: list[dict] = []

    async def broadcast(event: dict) -> None:
        events.append(event)

    async def log(level: str, message: str) -> None:
        pass

    live = LiveGraph(SimpleNamespace(tab_id="t", run_id="r"), broadcast)
    asyncio.run(collect_items(plan, lambda sub: ExecutionContext(plan=sub, workspace=tmp_path, log=log), 64, 16, live=live))
    assert any(e["type"] == "node_pulse" and e["node_id"] == "ds" for e in events)
    assert any(e["type"] == "step_metrics" and "ds" in e["per_node"] for e in events)


def test_training_does_not_substitute_the_unselected_split(tmp_path: Path) -> None:
    Image.new("RGB", (256, 256)).save(tmp_path / "source.png")
    edges = [
        GraphEdge(id="a", source="src", source_handle="media", target="split", target_handle="media"),
        GraphEdge(id="b", source="split", source_handle="validation", target="vae", target_handle="media"),
    ]
    graph = GraphPayload(name="empty holdout", nodes=[
        GraphNode(id="src", type="load_image", params={"image_path": str(tmp_path / "source.png")}),
        GraphNode(id="split", type="dataset_split", params={"validation": 0.5}),
        GraphNode(id="vae", type="vae_encoder"),
    ], edges=edges)

    async def log(level: str, message: str) -> None:
        pass

    with pytest.raises(RuntimeError, match=r"No training media reached VAE Encoder from split\.validation"):
        plan = GraphCompiler.compile(graph)
        asyncio.run(collect_items(plan, lambda sub: ExecutionContext(plan=sub, workspace=tmp_path, log=log), 256, 16))
