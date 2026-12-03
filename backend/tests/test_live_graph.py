from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from latentflow.core import GraphCompiler, GraphNode, GraphPayload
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
