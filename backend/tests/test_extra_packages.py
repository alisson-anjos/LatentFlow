"""Packages that a workflow asks for and the interface installs."""

from __future__ import annotations

import sys
import time

import pytest
from fastapi.testclient import TestClient

from latentflow.core import extra_packages
from latentflow.core.setup_check import setup_issues
from latentflow.core.types import GraphNode
from latentflow.main import app


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(extra_packages, "_jobs", {"entropack": extra_packages._Job()})


def wait() -> dict:
    for _ in range(100):
        state = extra_packages.overview()[0]
        if state["state"] != "running":
            return state
        time.sleep(0.05)
    raise AssertionError("still running")


def test_the_workflow_asks_for_the_package(monkeypatch, tmp_path) -> None:
    node = GraphNode(id="dit", type="dit_model", params={"architecture": "MAGI-2", "quantization": "entropack",
                                                         "model_source": "local_safetensors_or_folder", "local_model_path": str(tmp_path)})
    monkeypatch.setattr(extra_packages, "missing", lambda name: True)
    assert [issue.code for issue in setup_issues([node])] == ["package_missing"]
    monkeypatch.setattr(extra_packages, "missing", lambda name: False)
    assert setup_issues([node]) == []


def test_install_runs_and_reports(monkeypatch) -> None:
    absent = [True]
    monkeypatch.setattr(extra_packages, "missing", lambda name: absent[0])
    monkeypatch.setattr(extra_packages, "commands", lambda name: [[sys.executable, "-c", "import sys; sys.exit('no network')"]])
    client = TestClient(app)
    assert client.post("/api/extra-packages/entropack/install").json()[0]["state"] in {"running", "failed"}
    assert wait()["state"] == "failed" and "no network" in wait()["log"]
    monkeypatch.setattr(extra_packages, "commands", lambda name: [[sys.executable, "-c", "pass"]])
    monkeypatch.setattr(extra_packages, "_run", lambda name, run=extra_packages._run: (absent.__setitem__(0, False), run(name)))
    client.post("/api/extra-packages/entropack/install")
    assert wait()["installed"] and wait()["state"] == "idle"
    assert client.post("/api/extra-packages/something-else/install").status_code == 404


def test_pytorch_is_never_replaced() -> None:
    first, second = extra_packages.commands("entropack")
    assert not any(part.startswith("torch") for part in first)
    assert second[-2:] == ["--no-deps", "entropack"]
