"""Tests for core custom_modules router registration, UIExtensionSpec, pyproject UI config, and web asset serving."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from latentflow.core import custom_modules as cm


def test_custom_module_router_ui_extension_and_web_assets(tmp_path: Path, monkeypatch) -> None:
    mod_root = tmp_path / "custom_modules"
    plugin_dir = mod_root / "sample_ui_plugin"
    (plugin_dir / "web").mkdir(parents=True)
    (plugin_dir / "assets").mkdir(parents=True)

    (plugin_dir / "pyproject.toml").write_text(
        '[project]\nname = "sample-ui-plugin"\nversion = "0.2.0"\ndescription = "Test UI plugin"\n\n'
        '[[tool.latentflow.ui]]\nid = "sample_settings"\ntitle = "Sample Settings"\nslot = "settings"\npanel = "panel.html"\n',
        encoding="utf-8",
    )
    (plugin_dir / "web" / "index.js").write_text(
        "export function setup(api) { api.registerTopBarAction({ id: 'sample_btn', label: 'Sample' }); }\n",
        encoding="utf-8",
    )
    (plugin_dir / "web" / "panel.html").write_text("<div>Sample Panel</div>\n", encoding="utf-8")
    (plugin_dir / "assets" / "sample_test_node.svg").write_text("<svg></svg>\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(
        "from fastapi import APIRouter\n"
        "from latentflow.core.custom_modules import UIExtensionSpec, register_module_router, register_ui_extension\n\n"
        "router = APIRouter(prefix='/api/custom-modules/sample-ui')\n\n"
        "@router.get('/hello')\n"
        "def say_hello():\n"
        "    return {'hello': 'world'}\n\n"
        "register_module_router(router)\n"
        "register_ui_extension(UIExtensionSpec(id='sample_btn', title='Sample Action', icon='sparkles', accent='#38bdf8'))\n",
        encoding="utf-8",
    )

    # Snapshot and restore global module registries so other tests stay untouched
    prev_roots = cm.get_custom_module_roots
    monkeypatch.setattr(cm, "get_custom_module_roots", lambda: [mod_root])
    try:
        loaded = cm.discover_and_load_custom_modules(force_reload=True)
        assert len(loaded) == 1
        rec = loaded[0]
        assert rec["folder"] == "sample_ui_plugin"
        assert rec["status"] == "loaded"
        assert rec["web_entry"] == "/api/custom-modules/web/sample_ui_plugin/index.js"
        assert rec["asset_types"] == ["sample_test_node"]
        ext_ids = {e["id"] for e in rec["ui_extensions"]}
        assert ext_ids == {"sample_settings", "sample_btn"}
        settings_ext = next(e for e in rec["ui_extensions"] if e["id"] == "sample_settings")
        assert settings_ext["panel_url"] == "/api/custom-modules/web/sample_ui_plugin/panel.html"

        # Real core endpoints + real mount logic (the same functions main.py calls)
        test_app = FastAPI()
        test_app.include_router(cm.create_custom_modules_router())
        cm.mount_custom_module_routers(test_app)

        client = TestClient(test_app)
        assert client.get("/api/custom-modules/sample-ui/hello").json() == {"hello": "world"}

        js_res = client.get("/api/custom-modules/web/sample_ui_plugin/index.js")
        assert js_res.status_code == 200
        assert "export function setup" in js_res.text
        assert "javascript" in js_res.headers["content-type"]

        html_res = client.get("/api/custom-modules/web/sample_ui_plugin/panel.html")
        assert html_res.status_code == 200
        assert "Sample Panel" in html_res.text
        assert html_res.headers["content-security-policy"] == cm.WEB_HTML_CSP

        asset_res = client.get("/api/custom-modules/asset/sample_test_node")
        assert asset_res.status_code == 200
        assert asset_res.headers["x-content-type-options"] == "nosniff"

        payload = client.get("/api/custom-modules").json()
        assert payload["asset_types"] == ["sample_test_node"]
        assert {e["id"] for e in payload["ui_extensions"]} == {"sample_settings", "sample_btn"}

        # Reject path traversal outside module's web/ directory
        assert cm.resolve_custom_module_web_file("sample_ui_plugin", "../pyproject.toml") is None
        assert client.get("/api/custom-modules/web/sample_ui_plugin/../pyproject.toml").status_code == 404
    finally:
        monkeypatch.setattr(cm, "get_custom_module_roots", prev_roots)
        # Leave an empty registry instead of importing the real repo custom_modules.
        cm._reset_state()
        cm._INITIALIZED = False
