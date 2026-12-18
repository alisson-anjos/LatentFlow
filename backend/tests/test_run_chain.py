"""Chaining trainings: ``@latest:<output name>`` warm starts, the fixed output folder and queue skipping."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

import latentflow.nodes  # noqa: F401  (registers the node types)

from latentflow.core import GraphCompiler, GraphNode, GraphPayload
from latentflow.core.database import db_create_run, db_finish_run, db_get_run_detail, init_db
from latentflow.engine.runner import QueuedJob, TrainingManager
from latentflow.training.config import read_config
from latentflow.training.resume import find_latest_tab_checkpoint
from latentflow.training.run_chain import (
    reference_name,
    resolve_path_reference,
    resolve_reference,
    run_output_folder,
    warm_start_reference,
)


def _graph(name: str, out: Path, warm: str = "", per_run: bool | None = None) -> dict:
    trainer = {"output_name": name, "output_dir": str(out)}
    if per_run is not None:
        trainer["per_run_folder"] = per_run
    return {"nodes": [{"id": "tr", "type": "trainer_engine", "params": trainer},
                      {"id": "lora", "type": "lora_adapter", "params": {"init_from_lora_path": warm}},
                      {"id": "dit", "type": "dit_model", "params": {"architecture": "flux2"}}]}


def _write(folder: Path, *files: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for file in files:
        (folder / file).write_bytes(b"x")


def test_references_are_recognised_and_plain_paths_are_not() -> None:
    assert reference_name("@latest:high pass.safetensors") == "high_pass"
    assert reference_name("  @LATEST:mid ") == "mid"
    assert reference_name("./workspace/runs/a/x.safetensors") is None
    assert reference_name("") is None
    with pytest.raises(RuntimeError, match="names no run"):
        reference_name("@latest:")
    assert warm_start_reference(_graph("low", Path("/o"), "@latest:mid")) == "mid"
    assert warm_start_reference(_graph("low", Path("/o"), "/a/b.safetensors")) is None


def test_the_newest_completed_run_with_the_name_is_used(tmp_path: Path) -> None:
    _write(tmp_path / "new", "high.safetensors", "high_step000100.safetensors")
    _write(tmp_path / "old", "high.safetensors")
    _write(tmp_path / "other", "mid.safetensors")
    runs = [("other", _graph("mid", tmp_path)), ("new", _graph("high", tmp_path)), ("old", _graph("high", tmp_path))]
    assert resolve_reference("high", runs, tmp_path) == tmp_path / "new" / "high.safetensors"
    _write(tmp_path / "stepsonly", "high_step000050.safetensors", "high_step000200.safetensors")
    assert resolve_reference("high", [("stepsonly", _graph("high", tmp_path))], tmp_path).name == "high_step000200.safetensors"
    with pytest.raises(RuntimeError, match="no completed training"):
        resolve_reference("low", runs, tmp_path)


def test_a_fixed_output_folder_has_no_run_subfolder(tmp_path: Path) -> None:
    _write(tmp_path / "fixed", "high.safetensors")
    graph = _graph("high", tmp_path / "fixed", per_run=False)
    assert run_output_folder(graph["nodes"][0]["params"], "abc", tmp_path) == tmp_path / "fixed"
    assert resolve_reference("high", [("abc", graph)], tmp_path) == tmp_path / "fixed" / "high.safetensors"
    nodes = [GraphNode(id="tr", type="trainer_engine", params={"output_dir": "./workspace/runs", "per_run_folder": False})]
    plan = GraphCompiler.compile(GraphPayload(name="f", nodes=nodes, edges=[]))
    workspace = tmp_path / "workspace"
    config = read_config(plan, 1, 1e-4, "mse(pred, target)", workspace, "run1")
    assert config.output_dir == workspace / "runs" and config.output_root == workspace / "runs"


def test_the_default_keeps_a_folder_per_run(tmp_path: Path) -> None:
    nodes = [GraphNode(id="tr", type="trainer_engine", params={"output_dir": "./workspace/runs", "output_name": "my lora"})]
    config = read_config(GraphCompiler.compile(GraphPayload(name="d", nodes=nodes, edges=[])), 1, 1e-4,
                         "mse(pred, target)", tmp_path / "workspace", "run1")
    assert config.output_dir == tmp_path / "workspace" / "runs" / "run1" and config.output_name == "my_lora"


def test_references_resolve_from_the_run_history(tmp_path: Path) -> None:
    init_db()
    _write(tmp_path / "r_done", "high.safetensors")
    _write(tmp_path / "r_failed", "high.safetensors")
    for run_id, status in (("r_done", "completed"), ("r_failed", "error")):
        db_create_run(run_id=run_id, tab_id="t", workflow_name="w", modality="image", status="queued",
                      graph=_graph("high", tmp_path))
        db_finish_run(run_id, status=status)
        time.sleep(0.01)
    resolved = resolve_path_reference("@latest:high", tmp_path)
    assert resolved == (tmp_path / "r_done" / "high.safetensors", "high")
    assert resolve_path_reference("/some/file.safetensors", tmp_path) is None


def test_resume_latest_finds_checkpoints_in_a_fixed_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from safetensors.torch import save_file

    save_file({"w": torch.zeros(1)}, str(tmp_path / "high_step000300.safetensors"))
    graph = _graph("high", tmp_path, per_run=False)
    monkeypatch.setattr("latentflow.core.database.db_previous_training_graphs", lambda tab: [("r1", graph)])
    point = find_latest_tab_checkpoint("t", tmp_path, "high", {"architecture": "flux2"})
    assert point is not None and point.step == 300


def test_a_failed_pass_skips_the_queued_passes_that_depend_on_it(tmp_path: Path) -> None:
    init_db()
    graphs = {"high": _graph("high", tmp_path), "mid": _graph("mid", tmp_path, "@latest:high"),
              "low": _graph("low", tmp_path, "@latest:mid"), "solo": _graph("solo", tmp_path)}
    jobs = {}
    for name, graph in graphs.items():
        db_create_run(run_id=name, tab_id=name, workflow_name=name, modality="image", status="queued", graph=graph)
        jobs[name] = QueuedJob(job_id=name, tab_id=name, workflow_name=name, modality="image", plan=None,
                               graph_snapshot=graph)
    manager = TrainingManager()
    events: list[dict] = []

    async def listen(event: dict) -> None:
        events.append(event)

    manager.add_listener(listen)
    manager._queue = list(jobs.values())
    jobs["high"].status = "error"
    asyncio.run(manager._skip_dependents(jobs["high"]))
    assert [jobs[n].status for n in ("mid", "low", "solo")] == ["skipped", "skipped", "queued"]
    assert db_get_run_detail("mid")["status"] == "error" and "@latest:high" in db_get_run_detail("mid")["error_message"]
    assert db_get_run_detail("solo")["status"] == "queued"
    assert {e["run_id"] for e in events if e["type"] == "run_error"} == {"mid", "low"}


def test_the_assistant_waits_for_a_run_and_reports_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    from latentflow.assistant.tools import runs

    statuses = iter(["queued", "running", "completed"])

    async def fake_call(method: str, path: str, body=None, params=None):
        if path == "/api/runs":
            return {"tab1": {"run_id": "r9", "status": "running"}}
        if path == "/api/runs/r9":
            return {"run_id": "r9", "status": next(statuses), "metrics": [{"step": 1, "loss": 0.5}], "logs": []}
        return {"run_id": "slow", "status": "running", "current_step": 3, "max_steps": 10}

    monkeypatch.setattr(runs, "call", fake_call)
    monkeypatch.setattr(runs, "POLL_SECONDS", 0.0)
    done = asyncio.run(runs.wait(tab_id="tab1", timeout_seconds=60))
    assert done["finished"] is True and done["status"] == "completed" and done["run_id"] == "r9"
    monkeypatch.setattr(runs, "WAIT_LIMIT", 0)
    late = asyncio.run(runs.wait(run_id="slow", timeout_seconds=1))
    assert late["finished"] is False and late["current_step"] == 3
    with pytest.raises(RuntimeError, match="run_id"):
        asyncio.run(runs.wait(tab_id="nobody"))
