from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from latentflow.core import GraphCompiler
from latentflow.core.database import db_create_run, db_delete_run, init_db
from latentflow.core.node_history import rows_of
from latentflow.core.types import GraphNode, GraphPayload
from latentflow.training.node_history import NodeHistory


def _record(tmp_path: Path, run_id: str) -> None:
    plan = GraphCompiler.compile(GraphPayload(name="h", nodes=[GraphNode(id="opt", type="optimizer")], edges=[]))
    db_create_run(run_id, "tab-h", "workflow")
    history = NodeHistory(plan, run_id, tmp_path / run_id)
    for step in (1, 2, 3):
        history.record(step, {"opt": {"primary_label": "Grad Norm", "primary_value": f"{step}.0", "chart_key": "grad_norm",
                                      "chart_value": float(step), "step_ms": 5.0, "preview_image": "data:big",
                                      "details": {"lr": "1e-4", "gallery": ["x"]}}})


def test_history_is_stored_exported_and_deleted(tmp_path: Path, monkeypatch) -> None:
    from latentflow.main import app

    monkeypatch.setenv("LATENTFLOW_DB_PATH", str(tmp_path / "h.db"))
    monkeypatch.setenv("LATENTFLOW_AUTH_ENABLED", "false")
    init_db()
    _record(tmp_path, "run-a")
    _record(tmp_path, "run-b")
    lines = (tmp_path / "run-a" / "node_metrics.jsonl").read_text().splitlines()
    assert len(lines) == 3 and "data:big" not in lines[0] and json.loads(lines[0])["details"] == {"lr": "1e-4"}
    client = TestClient(app)
    runs = client.get("/api/node-history", params={"tab_id": "tab-h", "node_id": "opt"}).json()["runs"]
    assert {r["run_id"] for r in runs} == {"run-a", "run-b"}
    assert runs[0]["first"] == 1 and runs[0]["last"] == 3 and runs[0]["points"][-1] == [3, 3.0]
    exported = client.get("/api/node-history/export", params={"run_id": "run-a"})
    assert exported.text.splitlines()[0].startswith("step,node_id,node_type") and len(exported.text.splitlines()) == 4
    assert client.delete("/api/node-history").status_code == 422  # never everything at once
    assert client.delete("/api/node-history", params={"run_id": "run-a", "node_id": "opt"}).json() == {"deleted": 3}
    db_delete_run("run-b")
    assert not rows_of("run-b") and (tmp_path / "run-a" / "node_metrics.jsonl").is_file()
