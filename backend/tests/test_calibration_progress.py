from __future__ import annotations

import asyncio
from types import SimpleNamespace

from latentflow.engine.calibration_progress import EncoderProgress
from latentflow.engine.download_progress import LivePhaseReporter


def test_the_encoder_node_and_the_bar_follow_the_work() -> None:
    sent: list[dict] = []

    async def run() -> None:
        async def broadcast(event: dict) -> None:
            sent.append(event)

        async def log(*args) -> None:
            pass

        session = SimpleNamespace(tab_id="t", run_id="r", status="running", stop_event=asyncio.Event())
        reporter = LivePhaseReporter(asyncio.get_running_loop(), session, broadcast, log)
        progress = EncoderProgress(asyncio.get_running_loop(), session, broadcast, reporter, "enc", "Target", 40.0, 80.0)

        def work() -> None:
            progress.loading(4, 4)
            assert progress.features(32, 32)
            session.stop_event.set()
            assert not progress.features(32, 32)

        await asyncio.to_thread(work)
        await asyncio.sleep(0.1)

    asyncio.run(run())
    bars = [e["percent"] for e in sent if e["type"] == "phase_progress"]
    assert bars[:2] == [56.0, 80.0]
    assert any(e["type"] == "node_pulse" and e["node_id"] == "enc" for e in sent)
    assert any(e["type"] == "step_metrics" and e["per_node"]["enc"]["primary_value"] == "32/32" for e in sent)


def test_finished_run_rejects_late_phase_and_clear_events() -> None:
    async def run():
        sent = []
        async def broadcast(event):
            sent.append(event)
        async def log(*args):
            pass
        session = SimpleNamespace(tab_id="t", run_id="r", status="running")
        reporter = LivePhaseReporter(asyncio.get_running_loop(), session, broadcast, log)
        reporter.report("loading", "Late progress", 50, force=True)
        reporter.clear()
        session.status = "completed"
        await asyncio.sleep(0.05)
        assert sent == []
    asyncio.run(run())
