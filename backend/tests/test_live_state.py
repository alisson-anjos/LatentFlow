from __future__ import annotations

import asyncio

from latentflow.engine.runner import RunSession, TrainingManager


def test_a_reloaded_page_gets_the_bar_and_the_working_node() -> None:
    manager = TrainingManager()
    session = RunSession(tab_id="t", run_id="r", workflow_name="w", modality="image")
    manager._sessions["t"] = session

    def send(**event) -> None:
        asyncio.run(manager.broadcast({"tab_id": "t", "run_id": "r", **event}))

    send(type="phase_progress", phase="loading", label="Loading transformer", percent=60.0, detail="")
    send(type="node_pulse", node_id="dit")
    shown = manager.list_runs()["t"]
    assert shown["phase_progress"]["label"] == "Loading transformer" and shown["pulsing_node_id"] == "dit"
    send(type="step_metrics", per_node={"dit": {"chart_value": 1}})
    send(type="step_metrics", no_loss=True, per_node={"vae": {"chart_value": 2}})
    shown = manager.list_runs()["t"]
    assert shown["phase_progress"] is None and set(shown["per_node"]) == {"dit", "vae"}
    asyncio.run(manager.broadcast({"type": "node_pulse", "tab_id": "t", "run_id": "an older run", "node_id": "x"}))
    send(type="run_completed")
    assert manager.list_runs()["t"]["pulsing_node_id"] is None
