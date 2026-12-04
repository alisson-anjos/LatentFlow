"""Plugin contract test: the shipped `_example_module` must keep loading and working, and the
record / payload key sets must never lose a key (additive changes only).

If this test fails after a core change, that change breaks community modules: restore the
key or bump PLUGIN_API_VERSION's major and document the migration.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from latentflow.core import custom_modules as cm
from latentflow.core.registry import NodeRegistry
from latentflow.execution import core as execution_core

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "custom_modules" / "_example_module"

# Frozen at plugin API 1.0. Only ever ADD to these lists.
FROZEN_RECORD_KEYS = {
    "folder", "name", "version", "description", "path", "has_requirements", "has_pyproject",
    "status", "error", "templates_loaded", "locales_loaded", "assets_loaded", "asset_types",
    "web_entry", "ui_extensions", "warnings", "api_version", "requires_latentflow",
    "declared_dependencies", "install", "routes", "has_python_entry", "disabled_reason",
}
FROZEN_PAYLOAD_KEYS = {"modules", "ui_extensions", "asset_types", "api_version"}
FROZEN_UI_EXTENSION_KEYS = {
    "id", "title", "subtitle", "icon", "accent", "slot", "panel_url", "script_url",
    "node_types", "max_width", "module_folder",
}
FROZEN_PUBLIC_API = {
    "PLUGIN_API_VERSION", "UIExtensionSpec", "register_module_router", "register_ui_extension",
    "discover_and_load_custom_modules", "get_loaded_custom_modules", "get_custom_module_templates",
    "get_custom_module_locales", "get_custom_module_asset", "get_custom_module_routers",
    "get_custom_module_ui_extensions", "resolve_custom_module_web_file",
}


@pytest.fixture
def example_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    if not EXAMPLE.is_dir():
        pytest.skip("custom_modules/_example_module not present")
    root = tmp_path / "custom_modules"
    shutil.copytree(EXAMPLE, root / "example_module", ignore=shutil.ignore_patterns("__pycache__"))
    for var in ("LATENTFLOW_DISABLE_CUSTOM_MODULES", "LATENTFLOW_DISABLED_MODULES", "LATENTFLOW_MODULE_ALLOWLIST"):
        monkeypatch.delenv(var, raising=False)
    nodes_before = set(NodeRegistry._nodes)
    executors_before = set(execution_core._EXECUTORS)
    monkeypatch.setattr(cm, "get_custom_module_roots", lambda: [root])
    yield root
    monkeypatch.undo()
    # The example registers a node + executor globally; remove them so other tests see core only.
    for key in set(NodeRegistry._nodes) - nodes_before:
        NodeRegistry._nodes.pop(key, None)
    for key in set(execution_core._EXECUTORS) - executors_before:
        execution_core._EXECUTORS.pop(key, None)
    # Leave an empty registry; reloading the real repo custom_modules here would run their
    # startup side effects (env changes, core monkeypatches) for the rest of the session.
    cm._reset_state()
    cm._INITIALIZED = False


def test_example_module_contract(example_root: Path) -> None:
    loaded = cm.discover_and_load_custom_modules(force_reload=True)
    assert len(loaded) == 1
    rec = loaded[0]
    assert rec["folder"] == "example_module"
    assert rec["status"] == "loaded", rec["error"]
    assert FROZEN_RECORD_KEYS <= set(rec)
    assert rec["web_entry"] == "/api/custom-modules/web/example_module/index.js"
    assert any(e["id"] == "example_module" for e in rec["ui_extensions"])
    for ext in rec["ui_extensions"]:
        assert FROZEN_UI_EXTENSION_KEYS <= set(ext)

    app = FastAPI()
    app.include_router(cm.create_custom_modules_router())
    records = {r["folder"]: r for r in cm.mount_custom_module_routers(app)}
    assert records["example_module"]["status"] == "loaded"
    assert "GET /api/custom-modules/example/ping" in records["example_module"]["routes"]

    client = TestClient(app)
    assert client.get("/api/custom-modules/example/ping").json() == {"status": "ok", "module": "example_module"}

    js = client.get(rec["web_entry"])
    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"]
    assert js.headers["x-content-type-options"] == "nosniff"

    body = client.get("/api/custom-modules").json()
    assert FROZEN_PAYLOAD_KEYS <= set(body)
    assert body["api_version"] == cm.PLUGIN_API_VERSION
    assert FROZEN_RECORD_KEYS <= set(body["modules"][0])
    assert any(e["id"] == "example_module" for e in body["ui_extensions"])
    locales = client.get("/api/custom-modules/locales").json()
    # The example is the full-featured reference: every extension point must stay exercised.
    assert {"pt", "es", "ru", "zh"} <= set(locales)
    assert rec["warnings"] == [], rec["warnings"]
    assert rec["api_version"] == "1.0"
    assert rec["asset_types"] == ["example_color_balance"]
    assert rec["templates_loaded"] == 1 and rec["locales_loaded"] == 4
    slots = {e["id"]: e["slot"] for e in rec["ui_extensions"]}
    assert slots == {
        "example_module": "topbar",
        "example_module.panel": "settings",
        "example_module.node_panel": "inspector",
    }
    panel = client.get("/api/custom-modules/web/example_module/panel.html")
    assert panel.status_code == 200
    assert panel.headers["content-security-policy"] == cm.WEB_HTML_CSP
    art = client.get("/api/custom-modules/asset/example_color_balance")
    assert art.status_code == 200 and art.headers["content-type"].startswith("image/svg+xml")
    assert art.headers["content-security-policy"] == cm.ASSET_CSP
    templates = cm.get_custom_module_templates()
    assert [t["id"] for t in templates] == ["example_module_color_balance"]
    from latentflow.core.availability import annotate_template

    assert "availability" in annotate_template(templates[0])


def test_public_api_surface_is_stable() -> None:
    for name in FROZEN_PUBLIC_API:
        assert hasattr(cm, name), name
    assert cm.PLUGIN_API_VERSION.split(".")[0] == "1"
    assert set(cm.RECORD_KEYS) >= FROZEN_RECORD_KEYS
    assert set(cm.PAYLOAD_KEYS) >= FROZEN_PAYLOAD_KEYS
