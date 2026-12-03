from __future__ import annotations

import asyncio
from types import SimpleNamespace

from latentflow.core import GraphCompiler, GraphNode, GraphPayload
from latentflow.training.stages import StageReporter


def test_stages_light_only_the_node_doing_the_work() -> None:
    graph = GraphPayload(name="s", nodes=[GraphNode(id="d", type="dit_model"), GraphNode(id="o", type="optimizer")], edges=[])
    sent: list[tuple[str, str]] = []

    async def broadcast(event: dict) -> None:
        sent.append((event["stage"], event["node_id"]))

    async def run() -> None:
        reporter = StageReporter(asyncio.get_running_loop(), GraphCompiler.compile(graph),
                                 SimpleNamespace(tab_id="t", run_id="r"), broadcast)

        def work() -> None:
            for stage in ("forward", "backward", "loss", "optimize", "forward"):
                reporter.enter(stage)

        await asyncio.to_thread(work)
        await asyncio.sleep(0.05)

    asyncio.run(run())
    # same node twice in a row is not re-sent; stages without a node are skipped
    assert sent == [("forward", "d"), ("optimize", "o"), ("forward", "d")]
