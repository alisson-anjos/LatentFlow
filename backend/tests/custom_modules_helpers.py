"""Shared fixtures for the custom-module tests: a temporary module root and a minimal app."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI

from latentflow.core import custom_modules as cm
from latentflow.core.custom_modules import discovery
from latentflow.core.registry import NodeRegistry


def write_module(root: Path, folder: str, *, init: str | None = None, files: dict[str, str] | None = None) -> Path:
    mod = root / folder
    mod.mkdir(parents=True, exist_ok=True)
    if init is not None:
        (mod / "__init__.py").write_text(init, encoding="utf-8")
    for rel, content in (files or {}).items():
        target = mod / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return mod


@pytest.fixture
def modroot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A temporary module root (the repo's own custom_modules are never imported) and a loader."""
    root = tmp_path / "custom_modules"
    root.mkdir()
    monkeypatch.delenv("LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES", raising=False)
    monkeypatch.delenv("LATENTFLOW_AUTO_INSTALL_MODULES", raising=False)
    monkeypatch.setattr(discovery, "get_custom_module_roots", lambda: [root])

    def load() -> dict[str, dict[str, Any]]:
        return {r["folder"]: r for r in cm.discover_and_load_custom_modules(force_reload=True)}

    nodes = dict(NodeRegistry._nodes)
    yield root, load
    monkeypatch.setattr(discovery, "get_custom_module_roots", lambda: [])
    cm.discover_and_load_custom_modules(force_reload=True)  # leave an empty registry behind
    NodeRegistry._nodes.clear()  # and none of the test modules' nodes (they would leak into later tests)
    NodeRegistry._nodes.update(nodes)


def make_app() -> FastAPI:
    """The real core /api/custom-modules* endpoints plus stand-ins for other core routes."""
    app = FastAPI()
    app.include_router(cm.create_custom_modules_router())

    @app.post("/api/train/start")
    def core_train_start() -> dict:
        return {"core": True}

    @app.get("/api/runs/{run_id}")
    def core_run(run_id: str) -> dict:
        return {"core_run": run_id}

    return app
