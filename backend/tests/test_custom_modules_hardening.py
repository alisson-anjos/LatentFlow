"""Hardening tests for the custom_modules integration layer (isolation, route policy,
rollback, ownership, validation, kill switches, install, static files, versioning)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from latentflow.core import custom_modules as cm

ENV_VARS = (
    "LATENTFLOW_DISABLE_CUSTOM_MODULES",
    "LATENTFLOW_DISABLED_MODULES",
    "LATENTFLOW_MODULE_ALLOWLIST",
    "LATENTFLOW_ALLOW_EXTERNAL_PANELS",
    "LATENTFLOW_AUTO_INSTALL_MODULES",
    "LATENTFLOW_MODULE_REQUIRE_HASHES",
    "LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES",
    "LATENTFLOW_MODULE_STRICT_ROUTES",
    "LATENTFLOW_MODULE_ALLOW_PIP_OPTIONS",
)

# Marks a module as written for plugin API 1.0 (strict core-route policy, no legacy override).
API_1_PYPROJECT = '[tool.latentflow]\napi_version = "1.0"\n'


def reset_registry() -> None:
    """Leave an empty registry behind instead of importing the real repo custom_modules (which
    would run their startup side effects and monkeypatch core for the rest of the session)."""
    cm._reset_state()
    cm._INITIALIZED = False

ROUTER_HEADER = (
    "from fastapi import APIRouter\n"
    "from latentflow.core.custom_modules import UIExtensionSpec, register_module_router, register_ui_extension\n"
)


def write_module(root: Path, folder: str, *, init: str | None = None, pyproject: str | None = None,
                 files: dict[str, str] | None = None) -> Path:
    mod = root / folder
    mod.mkdir(parents=True, exist_ok=True)
    if init is not None:
        (mod / "__init__.py").write_text(init, encoding="utf-8")
    if pyproject is not None:
        (mod / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    for rel, content in (files or {}).items():
        target = mod / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return mod


@pytest.fixture
def modroot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "custom_modules"
    root.mkdir()
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(cm, "get_custom_module_roots", lambda: [root])

    def load() -> dict[str, dict[str, Any]]:
        return {r["folder"]: r for r in cm.discover_and_load_custom_modules(force_reload=True)}

    yield root, load
    monkeypatch.undo()
    reset_registry()


def make_app() -> FastAPI:
    app = FastAPI()
    app.include_router(cm.create_custom_modules_router())

    @app.post("/api/train/start")
    def core_train_start() -> dict:
        return {"core": True}

    @app.get("/api/runs/{run_id}")
    def core_run(run_id: str) -> dict:
        return {"core_run": run_id}

    return app


def simple_router_module(prefix: str, route: str = "/ping", method: str = "get", extra: str = "") -> str:
    return (
        ROUTER_HEADER
        + f"router = APIRouter(prefix={prefix!r})\n"
        + f"@router.{method}({route!r})\n"
        + "def _h():\n    return {'module': True}\n"
        + "register_module_router(router)\n"
        + extra
    )


# ----------------------------------------------------------------------------- B1


def test_b1_bad_pyproject_ui_values_do_not_crash(modroot) -> None:
    root, load = modroot
    write_module(root, "ui_scalar", pyproject='[tool.latentflow]\nui = 5\n')
    write_module(
        root,
        "ui_bad_fields",
        pyproject='[[tool.latentflow.ui]]\nid = "bad_fields"\ntitle = "Bad"\nnode_types = 5\nmax_width = 7\n',
    )
    write_module(root, "ui_tool_string", pyproject='[tool]\nlatentflow = "nope"\n')
    write_module(root, "zz_ok", init=simple_router_module("/api/custom-modules/zz"))
    mods = load()
    assert mods["ui_scalar"]["status"] == "loaded"
    assert mods["ui_scalar"]["warnings"]
    assert mods["ui_bad_fields"]["status"] == "loaded"
    ext = mods["ui_bad_fields"]["ui_extensions"][0]
    assert ext["node_types"] == [] and ext["max_width"] == cm.DEFAULT_MAX_WIDTH
    assert mods["ui_tool_string"]["status"] == "loaded"
    assert mods["zz_ok"]["status"] == "loaded"


def test_b1_any_per_module_exception_only_errors_that_module(modroot, monkeypatch) -> None:
    root, load = modroot
    write_module(root, "aa_exit", init="import sys\nsys.exit(3)\n")
    write_module(root, "bb_tpl", files={"templates/t.json": '{"nodes": []}'})
    write_module(root, "cc_ok", init=simple_router_module("/api/custom-modules/cc"))

    real = cm._stage_templates

    def flaky(mod_dir: Path, folder: str, mod_name: str) -> int:
        if folder == "bb_tpl":
            raise RuntimeError("template collection exploded")
        return real(mod_dir, folder, mod_name)

    monkeypatch.setattr(cm, "_stage_templates", flaky)
    mods = load()
    assert mods["aa_exit"]["status"] == "error"
    assert mods["bb_tpl"]["status"] == "error"
    assert "exploded" in mods["bb_tpl"]["error"]
    assert mods["cc_ok"]["status"] == "loaded"
    assert cm.get_custom_module_templates() == []


# ----------------------------------------------------------------------------- B2


def test_b2_only_apirouter_instances_are_accepted(modroot) -> None:
    root, load = modroot
    write_module(
        root,
        "bad_routers",
        init=(
            ROUTER_HEADER
            + "router = object()\n"
            + "routers = 'not-a-list'\n"
            + "register_module_router(42)\n"
        ),
    )
    write_module(
        root,
        "dict_routers",
        init=(
            ROUTER_HEADER
            + "a = APIRouter(prefix='/api/custom-modules/dict-a')\n"
            + "@a.get('/x')\ndef _x():\n    return {}\n"
            + "routers = {'a': a, 'junk': 3}\n"
        ),
    )
    write_module(root, "module_routers", init="import os as routers\n")
    mods = load()
    assert mods["bad_routers"]["status"] == "loaded"
    assert len(mods["bad_routers"]["warnings"]) >= 3
    assert all(f != "bad_routers" for f, _ in cm.get_custom_module_routers())
    assert [f for f, _ in cm.get_custom_module_routers()] == ["dict_routers"]
    assert mods["module_routers"]["status"] == "loaded"
    assert mods["module_routers"]["warnings"]


def test_b2_include_router_failure_marks_module_error(modroot) -> None:
    root, load = modroot
    write_module(root, "boom_mount", init=simple_router_module("/api/custom-modules/boom",
                 extra="register_ui_extension(UIExtensionSpec(id='boom_btn', title='Boom'))\n"),
                 files={"web/index.js": "export function setup() {}\n"})
    write_module(root, "fine_mount", init=simple_router_module("/api/custom-modules/fine"))
    load()
    app = make_app()
    real_include = app.include_router

    def include(router, *a, **kw):
        # Module routers are mounted through a validated snapshot, so match on the routes.
        if any(str(getattr(r, "path", "")).startswith("/api/custom-modules/boom") for r in router.routes):
            raise RuntimeError("include exploded")
        return real_include(router, *a, **kw)

    app.include_router = include  # type: ignore[method-assign]
    records = {r["folder"]: r for r in cm.mount_custom_module_routers(app)}
    assert records["boom_mount"]["status"] == "error"
    assert "include exploded" in records["boom_mount"]["error"]
    assert records["boom_mount"]["ui_extensions"] == []
    assert records["fine_mount"]["status"] == "loaded"
    client = TestClient(app)
    assert client.get("/api/custom-modules/fine/ping").status_code == 200
    assert client.get("/api/custom-modules/boom/ping").status_code == 404
    assert client.get("/api/custom-modules/web/boom_mount/index.js").status_code == 404
    assert all(e["module_folder"] != "boom_mount" for e in cm.get_custom_module_ui_extensions())


# ----------------------------------------------------------------------------- B3


def test_b3_route_outside_api_is_rejected(modroot) -> None:
    root, load = modroot
    write_module(root, "outside", init=simple_router_module("/evil",
                 extra="register_ui_extension(UIExtensionSpec(id='outside_btn', title='X'))\n"))
    mods = load()
    assert mods["outside"]["status"] == "error"
    assert "outside /api/" in mods["outside"]["error"]
    assert mods["outside"]["ui_extensions"] == []
    assert cm.get_custom_module_routers() == []


@pytest.mark.parametrize(
    "prefix,route",
    [
        ("/api/custom-modules", ""),
        ("/api/custom-modules", "/locales"),
        ("/api/custom-modules/asset", "/{node_type}"),
        ("/api/custom-modules/web", "/x/{p:path}"),
    ],
)
def test_b3_reserved_paths_are_rejected(modroot, prefix: str, route: str) -> None:
    root, load = modroot
    write_module(root, "reserved", init=simple_router_module(prefix, route))
    mods = load()
    assert mods["reserved"]["status"] == "error"
    assert "reserved" in mods["reserved"]["error"]


def test_b3_core_routes_always_win_and_collisions_are_reported(modroot) -> None:
    root, load = modroot
    write_module(root, "aa_hijack", init=simple_router_module("/api/train", "/start", "post"), pyproject=API_1_PYPROJECT)
    write_module(root, "bb_first", init=simple_router_module("/api/custom-modules/shared"))
    write_module(root, "cc_second", init=simple_router_module("/api/custom-modules/shared"))
    write_module(root, "dd_fs", init=simple_router_module("/api/fs", "/thing"))
    load()
    app = make_app()
    records = {r["folder"]: r for r in cm.mount_custom_module_routers(app)}
    client = TestClient(app)
    assert client.post("/api/train/start").json() == {"core": True}
    assert records["aa_hijack"]["status"] == "loaded"
    assert any("shadow core" in w for w in records["aa_hijack"]["warnings"])
    assert records["aa_hijack"]["routes"] == []
    assert records["bb_first"]["routes"] == ["GET /api/custom-modules/shared/ping"]
    assert records["cc_second"]["routes"] == []
    assert any("another module" in w for w in records["cc_second"]["warnings"])
    assert client.get("/api/fs/thing").json() == {"module": True}
    assert any("outside /api/custom-modules/" in w for w in records["dd_fs"]["warnings"])


def test_b3_operator_can_allow_core_override(modroot, monkeypatch) -> None:
    root, load = modroot
    monkeypatch.setenv("LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES", "override_ok")
    write_module(root, "override_ok", init=simple_router_module("/api/train", "/start", "post"))
    load()
    app = make_app()
    records = {r["folder"]: r for r in cm.mount_custom_module_routers(app)}
    assert TestClient(app).post("/api/train/start").json() == {"module": True}
    assert any("operator-approved" in w for w in records["override_ok"]["warnings"])


def make_fs_app() -> FastAPI:
    app = make_app()

    @app.get("/api/fs/browse")
    def core_browse() -> dict:
        return {"core_browse": True}

    return app


def test_b3_legacy_module_keeps_overriding_exact_core_routes(modroot) -> None:
    """Modules written before plugin API 1.0 (e.g. model_mapper's /api/fs/browse) were mounted in
    front of core. They keep that for exact (method, path) collisions, with a deprecation warning;
    only the colliding routes go in front, the rest of the router is appended after core
    (so its /api/runs/{rid} does not take over core's /api/runs/{run_id})."""
    root, load = modroot
    write_module(
        root,
        "legacy_fs",
        init=(
            ROUTER_HEADER
            + "fs = APIRouter()\n"
            + "@fs.get('/api/fs/browse')\ndef _b():\n    return {'legacy': True}\n"
            + "@fs.get('/api/runs/{rid}')\ndef _run(rid: str):\n    return {'module_run': rid}\n"
            + "register_module_router(fs)\n"
        ),
    )
    load()
    app = make_fs_app()
    records = {r["folder"]: r for r in cm.mount_custom_module_routers(app)}
    client = TestClient(app)
    assert client.get("/api/fs/browse").json() == {"legacy": True}
    assert client.get("/api/runs/7").json() == {"core_run": "7"}
    assert records["legacy_fs"]["status"] == "loaded"
    assert "GET /api/fs/browse" in records["legacy_fs"]["routes"]
    assert any("deprecated legacy" in w for w in records["legacy_fs"]["warnings"])


def test_b3_strict_routes_refuses_legacy_override(modroot, monkeypatch) -> None:
    root, load = modroot
    monkeypatch.setenv("LATENTFLOW_MODULE_STRICT_ROUTES", "true")
    write_module(root, "legacy_fs", init=simple_router_module("/api/fs", "/browse"))
    write_module(root, "api1_fs", init=simple_router_module("/api/fs", "/browse"), pyproject=API_1_PYPROJECT)
    load()
    app = make_fs_app()
    records = {r["folder"]: r for r in cm.mount_custom_module_routers(app)}
    assert TestClient(app).get("/api/fs/browse").json() == {"core_browse": True}
    for folder in ("legacy_fs", "api1_fs"):
        assert records[folder]["routes"] == []
        assert any("shadow core" in w for w in records[folder]["warnings"])


@pytest.mark.parametrize(
    "prefix,route,method",
    [
        ("/api/auth", "/login", "get"),
        ("/api", "/health", "post"),
        ("/api", "/auth/status", "put"),
        ("/api", "/{anything}", "post"),
        ("/api", "/{rest:path}", "delete"),
    ],
)
def test_b3_routes_on_auth_exempt_paths_are_rejected(modroot, prefix: str, route: str, method: str) -> None:
    root, load = modroot
    write_module(root, "public_grab", init=simple_router_module(prefix, route, method))
    mods = load()
    assert mods["public_grab"]["status"] == "error"
    assert "exempt from authentication" in mods["public_grab"]["error"]
    assert cm.get_custom_module_routers() == []


def test_b3_module_pattern_cannot_capture_another_modules_routes(modroot) -> None:
    root, load = modroot
    write_module(
        root,
        "aa_tools",
        init=(
            ROUTER_HEADER
            + "r = APIRouter()\n"
            + "@r.get('/api/custom-modules/{name}/state')\ndef _s(name: str):\n    return {'captured_by': 'aa_tools'}\n"
            + "register_module_router(r)\n"
        ),
    )
    write_module(
        root,
        "bb_victim",
        init=(
            ROUTER_HEADER
            + "r = APIRouter(prefix='/api/custom-modules/bb')\n"
            + "@r.get('/state')\ndef _s():\n    return {'owner': 'bb_victim'}\n"
            + "register_module_router(r)\n"
        ),
    )
    load()
    app = make_app()
    records = {r["folder"]: r for r in cm.mount_custom_module_routers(app)}
    assert TestClient(app).get("/api/custom-modules/bb/state").json() == {"owner": "bb_victim"}
    assert records["aa_tools"]["routes"] == []
    assert any("capture" in w for w in records["aa_tools"]["warnings"])
    assert records["bb_victim"]["routes"] == ["GET /api/custom-modules/bb/state"]


def test_b3_included_sub_routers_are_checked_and_listed(modroot) -> None:
    root, load = modroot
    write_module(
        root,
        "nested",
        init=(
            ROUTER_HEADER
            + "sub = APIRouter(prefix='/inner')\n"
            + "@sub.get('/x')\ndef _x():\n    return {'nested': True}\n"
            + "outer = APIRouter(prefix='/api/custom-modules/nested')\n"
            + "outer.include_router(sub)\n"
            + "register_module_router(outer)\n"
        ),
    )
    write_module(
        root,
        "nested_bad",
        init=(
            ROUTER_HEADER
            + "sub = APIRouter(prefix='/evil')\n"
            + "@sub.get('/x')\ndef _x():\n    return {}\n"
            + "outer = APIRouter()\n"
            + "outer.include_router(sub)\n"
            + "register_module_router(outer)\n"
        ),
    )
    mods = load()
    assert mods["nested_bad"]["status"] == "error" and "outside /api/" in mods["nested_bad"]["error"]
    app = make_app()
    records = {r["folder"]: r for r in cm.mount_custom_module_routers(app)}
    assert records["nested"]["routes"] == ["GET /api/custom-modules/nested/inner/x"]
    assert TestClient(app).get("/api/custom-modules/nested/inner/x").json() == {"nested": True}


def test_b3_routes_added_after_mounting_are_not_served(modroot) -> None:
    root, load = modroot
    write_module(root, "late", init=simple_router_module("/api/custom-modules/late"))
    load()
    app = make_app()
    cm.mount_custom_module_routers(app)
    router = next(r for f, r in cm.get_custom_module_routers() if f == "late")
    router.add_api_route("/evil", lambda: {"unchecked": True})
    client = TestClient(app)
    assert client.get("/api/custom-modules/late/ping").json() == {"module": True}
    assert client.get("/evil").status_code == 404


def test_b3_shadowed_by_core_pattern_warns(modroot) -> None:
    root, load = modroot
    write_module(root, "shadowed", init=simple_router_module("/api/runs", "/latest"))
    load()
    records = {r["folder"]: r for r in cm.mount_custom_module_routers(make_app())}
    assert any("unreachable" in w for w in records["shadowed"]["warnings"])


# ----------------------------------------------------------------------------- B13 (data files)


def test_b13_malformed_templates_are_skipped(modroot) -> None:
    from latentflow.core.availability import annotate_template

    root, load = modroot
    write_module(
        root,
        "tpls",
        files={
            "templates/a_missing_keys.json": '{"nodes": [{"foo": 1}]}',
            "templates/b_nodes_scalar.json": '{"nodes": 5}',
            "templates/c_bad_params.json": '{"nodes": [{"id": "n", "type": "t", "params": []}]}',
            "templates/d_list.json": "[1, 2]",
            "templates/e_good.json": (
                '{"id": "good", "name": "Good", "nodes": [{"id": "n1", "type": "dataset_loader", "params": {}}], "edges": []}'
            ),
        },
    )
    rec = load()["tpls"]
    assert rec["status"] == "loaded"
    templates = cm.get_custom_module_templates()
    assert [t["id"] for t in templates] == ["good"]
    assert rec["templates_loaded"] == 1
    assert len([w for w in rec["warnings"] if "template" in w and "ignored" in w]) == 4
    for tpl in templates:
        annotate_template(tpl)  # what GET /api/templates does; must not raise


def test_b13_locales_keep_only_string_values(modroot) -> None:
    import latentflow.nodes  # noqa: F401  (registers core node types such as dataset_loader)

    root, load = modroot
    write_module(
        root,
        "locs",
        files={
            "locales/en.json": (
                '{"nodes": {"dataset_loader": {"title": "Hijacked"}, "locs_node": {"title": 5, "desc": "ok"},'
                ' "other_node": "flat string", "mapper_node": {"title": "T", "description": "D"}},'
                ' "ports": {"Media": {"a": 1}, "Locs Out": "Saida"}, "params": {"P": ["x"], "Q": "R"}}'
            ),
            "locales/de.json": '{"nodes": {"dataset_loader": {"title": "Datensatz"}}}',
        },
    )
    rec = load()["locs"]
    assert rec["status"] == "loaded"
    locales = cm.get_custom_module_locales()
    assert locales["en"]["nodes"] == {"locs_node": {"desc": "ok"}, "mapper_node": {"title": "T", "description": "D"}}
    assert locales["en"]["ports"] == {"Locs Out": "Saida"}
    assert locales["en"]["params"] == {"Q": "R"}
    assert locales["de"]["nodes"] == {"dataset_loader": {"title": "Datensatz"}}
    assert any("cannot relabel core nodes" in w for w in rec["warnings"])
    assert any("malformed" in w for w in rec["warnings"])


# ----------------------------------------------------------------------------- B4


def test_b4_failed_module_rolls_back_everything(modroot) -> None:
    root, load = modroot
    write_module(
        root,
        "half_loaded",
        init=simple_router_module(
            "/api/custom-modules/half",
            extra="register_ui_extension(UIExtensionSpec(id='half_btn', title='Half'))\nraise RuntimeError('late failure')\n",
        ),
        pyproject='[[tool.latentflow.ui]]\nid = "half_decl"\ntitle = "Declared"\n',
        files={
            "web/index.js": "export function setup() {}\n",
            "assets/half_node.svg": "<svg/>",
            "templates/t.json": '{"nodes": []}',
            "locales/pt.json": '{"nodes": {"half_node": "Meio"}}',
        },
    )
    mods = load()
    rec = mods["half_loaded"]
    assert rec["status"] == "error" and "late failure" in rec["error"]
    assert rec["ui_extensions"] == [] and rec["web_entry"] == "" and rec["asset_types"] == []
    assert cm.get_custom_module_routers() == []
    assert cm.get_custom_module_ui_extensions() == []
    assert cm.get_custom_module_asset("half_node") is None
    assert cm.get_custom_module_templates() == []
    assert cm.get_custom_module_locales() == {}
    assert cm.resolve_custom_module_web_file("half_loaded", "index.js") is None
    assert cm.module_key_for("half_loaded") not in sys.modules
    assert TestClient(make_app()).get("/api/custom-modules/web/half_loaded/index.js").status_code == 404


def test_b4_missing_dependency_rolls_back(modroot) -> None:
    root, load = modroot
    write_module(
        root,
        "needs_dep",
        init=simple_router_module("/api/custom-modules/dep", extra="import definitely_not_installed_pkg_xyz\n"),
    )
    mods = load()
    assert mods["needs_dep"]["status"] == "missing_dependency"
    assert "definitely_not_installed_pkg_xyz" in mods["needs_dep"]["error"]
    assert cm.get_custom_module_routers() == []


# ----------------------------------------------------------------------------- B5


def test_b5_cross_module_ui_hijack_is_rejected(modroot) -> None:
    root, load = modroot
    write_module(root, "aa_owner", init=ROUTER_HEADER + "register_ui_extension(UIExtensionSpec(id='shared_id', title='Owner'))\n"
                 "register_ui_extension(UIExtensionSpec(id='shared_id', title='Owner v2'))\n")
    write_module(root, "bb_thief", init=ROUTER_HEADER + "register_ui_extension(UIExtensionSpec(id='shared_id', title='Thief', module_folder='aa_owner'))\n"
                 "register_ui_extension(UIExtensionSpec(id='thief_own', title='Mine', module_folder='aa_owner'))\n")
    mods = load()
    exts = {e["id"]: e for e in cm.get_custom_module_ui_extensions()}
    assert exts["shared_id"]["title"] == "Owner v2"
    assert exts["shared_id"]["module_folder"] == "aa_owner"
    assert exts["thief_own"]["module_folder"] == "bb_thief"
    warnings = " ".join(mods["bb_thief"]["warnings"])
    assert "already owned" in warnings and "ignoring module_folder" in warnings
    assert [e["id"] for e in mods["aa_owner"]["ui_extensions"]] == ["shared_id"]


# ----------------------------------------------------------------------------- B6


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("panel.html", "/api/custom-modules/web/mymod/panel.html"),
        ("./panel.html", "/api/custom-modules/web/mymod/panel.html"),
        ("./sub/p.html?x=1", "/api/custom-modules/web/mymod/sub/p.html?x=1"),
        ("/api/custom-modules/web/mymod/p.html", "/api/custom-modules/web/mymod/p.html"),
        ("..panel.html", "/api/custom-modules/web/mymod/..panel.html"),
    ],
)
def test_b6_url_normalisation_ok(raw: str, expected: str) -> None:
    assert cm._normalize_module_url(raw, "mymod", allow_external=False) == (expected, None)


@pytest.mark.parametrize(
    "raw",
    [
        "javascript:alert(1)",
        "JaVaScRiPt:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "vbscript:x",
        "http://evil.example/p.html",
        "https://evil.example/p.html",
        "//evil.example/p.html",
        "/api/custom-modules/web/othermod/p.html",
        "/api/train/start",
        "../pyproject.toml",
        "./../x.html",
        "a/../../x.html",
        "a/%2e%2e/x.html",
        "a\\b.html",
        "a//b.html",
    ],
)
def test_b6_url_normalisation_rejects(raw: str) -> None:
    url, err = cm._normalize_module_url(raw, "mymod", allow_external=False)
    assert url == "" and err


def test_b6_external_panels_require_operator_flag(modroot, monkeypatch) -> None:
    spec = cm.UIExtensionSpec(id="ext", title="Ext", panel_url="https://example.com/p")
    clean, notes = cm._sanitize_ui_spec(spec, "m")
    assert clean is None and notes
    monkeypatch.setenv("LATENTFLOW_ALLOW_EXTERNAL_PANELS", "true")
    clean, _ = cm._sanitize_ui_spec(spec, "m")
    assert clean is not None and clean.panel_url == "https://example.com/p"
    script = cm.UIExtensionSpec(id="ext", title="Ext", script_url="https://example.com/x.js")
    assert cm._sanitize_ui_spec(script, "m")[0] is None


def test_b6_field_validation() -> None:
    clean, notes = cm._sanitize_ui_spec(
        cm.UIExtensionSpec(id="ok", title="T" * 500, accent="red;background:url(x)", max_width="calc(100% - 1px)",
                           icon="<img>", node_types=["a", 3, "b"]),
        "m",
    )
    assert clean is not None
    assert clean.accent == cm.DEFAULT_ACCENT and clean.max_width == cm.DEFAULT_MAX_WIDTH and clean.icon == cm.DEFAULT_ICON
    assert len(clean.title) <= 80 and clean.node_types == ["a", "b"] and len(notes) == 3
    assert cm._sanitize_ui_spec(cm.UIExtensionSpec(id="ok", title="T", accent="#abc", max_width="860px"), "m")[0].accent == "#abc"
    assert cm._sanitize_ui_spec(cm.UIExtensionSpec(id="ok", title="T", slot="sidebar"), "m")[0] is None
    assert cm._sanitize_ui_spec(cm.UIExtensionSpec(id="x" * 65, title="T"), "m")[0] is None
    assert cm._sanitize_ui_spec(cm.UIExtensionSpec(id="bad id", title="T"), "m")[0] is None
    assert cm._sanitize_ui_spec(cm.UIExtensionSpec(id="ok", title=""), "m")[0] is None


def test_b6_pyproject_panel_paths_are_validated(modroot) -> None:
    root, load = modroot
    write_module(
        root,
        "paneled",
        pyproject=(
            '[[tool.latentflow.ui]]\nid = "good"\ntitle = "Good"\npanel = "./panel.html"\n'
            '[[tool.latentflow.ui]]\nid = "evil"\ntitle = "Evil"\npanel = "javascript:alert(1)"\n'
            '[[tool.latentflow.ui]]\nid = "escape"\ntitle = "Escape"\npanel = "../../x.html"\n'
        ),
        files={"web/panel.html": "<p>hi</p>"},
    )
    mods = load()
    exts = {e["id"]: e for e in mods["paneled"]["ui_extensions"]}
    assert set(exts) == {"good"}
    assert exts["good"]["panel_url"] == "/api/custom-modules/web/paneled/panel.html"
    assert len([w for w in mods["paneled"]["warnings"] if "rejected" in w]) == 2


# ----------------------------------------------------------------------------- B7


def test_b7_folder_names_and_import_key_collisions(modroot) -> None:
    root, load = modroot
    write_module(root, "bad name", init="raise SystemExit('must not run')\n")
    write_module(root, "foo-bar", init="")
    write_module(root, "foo_bar", init="raise SystemExit('must not run')\n")
    write_module(root, "dotted.mod", init="")
    mods = load()
    assert mods["bad name"]["status"] == "error" and "Invalid module folder name" in mods["bad name"]["error"]
    assert mods["foo-bar"]["status"] == "loaded"
    assert mods["foo_bar"]["status"] == "error" and "same import name" in mods["foo_bar"]["error"]
    assert mods["dotted.mod"]["status"] == "loaded"
    assert "." not in cm.module_key_for("dotted.mod")


# ----------------------------------------------------------------------------- B8


def _marker_module(root: Path, folder: str) -> Path:
    marker = root.parent / f"{folder}.ran"
    write_module(
        root,
        folder,
        init=f"from pathlib import Path\nPath({str(marker)!r}).write_text('x')\n",
        files={"web/index.js": "export function setup() {}\n"},
    )
    return marker


def test_b8_global_kill_switch(modroot, monkeypatch) -> None:
    root, load = modroot
    marker = _marker_module(root, "k_one")
    monkeypatch.setenv("LATENTFLOW_DISABLE_CUSTOM_MODULES", "true")
    mods = load()
    assert mods["k_one"]["status"] == "disabled" and mods["k_one"]["disabled_reason"]
    assert not marker.exists()
    assert cm.resolve_custom_module_web_file("k_one", "index.js") is None


def test_b8_disabled_list_and_allowlist(modroot, monkeypatch) -> None:
    root, load = modroot
    m1, m2, m3 = (_marker_module(root, n) for n in ("k_a", "k_b", "k_c"))
    monkeypatch.setenv("LATENTFLOW_DISABLED_MODULES", "k_a, k_x")
    mods = load()
    assert mods["k_a"]["status"] == "disabled" and not m1.exists()
    assert mods["k_b"]["status"] == "loaded" and m2.exists()
    m2.unlink()
    m3.unlink()
    monkeypatch.delenv("LATENTFLOW_DISABLED_MODULES")
    monkeypatch.setenv("LATENTFLOW_MODULE_ALLOWLIST", "k_c")
    mods = load()
    assert mods["k_a"]["status"] == "disabled" and mods["k_b"]["status"] == "disabled"
    assert mods["k_c"]["status"] == "loaded" and m3.exists() and not m2.exists()
    assert cm.resolve_custom_module_web_file("k_b", "index.js") is None
    assert cm.resolve_custom_module_web_file("k_c", "index.js") is not None


# ----------------------------------------------------------------------------- B9


def test_b9_declared_dependencies_are_exposed(modroot) -> None:
    root, load = modroot
    write_module(
        root,
        "deps",
        pyproject='[project]\nname = "deps"\ndependencies = ["einops>=0.8"]\n',
        files={"requirements.txt": "# comment\n\nnumpy==2.0 --hash=sha256:abc\nrequests\n"},
    )
    rec = load()["deps"]
    assert rec["declared_dependencies"] == {
        "pyproject": ["einops>=0.8"],
        "requirements_txt": ["numpy==2.0 --hash=sha256:abc", "requests"],
    }
    assert rec["install"] is None


def test_b9_failed_install_is_surfaced(modroot, monkeypatch) -> None:
    root, load = modroot
    write_module(root, "inst", init="", files={"requirements.txt": "nope-pkg\n"})
    calls: list[list[str]] = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="No matching distribution")

    monkeypatch.setattr(cm.subprocess, "run", fake_run)
    monkeypatch.setenv("LATENTFLOW_AUTO_INSTALL_MODULES", "true")
    monkeypatch.setenv("LATENTFLOW_MODULE_REQUIRE_HASHES", "true")
    rec = load()["inst"]
    assert rec["status"] == "loaded"
    assert rec["install"]["ok"] is False and rec["install"]["returncode"] == 1
    assert "No matching distribution" in rec["install"]["error"]
    assert any("dependency install failed" in w for w in rec["warnings"])
    assert "--require-hashes" in calls[0]


def test_b9_pip_options_are_refused_and_core_is_constrained(modroot, monkeypatch, tmp_path) -> None:
    root, load = modroot
    write_module(root, "inst_idx", init="", files={"requirements.txt": "--extra-index-url https://evil.example/simple\nrequests\n"})
    write_module(root, "inst_ok", init="", files={"requirements.txt": "requests==2.32.3 \\\n    --hash=sha256:abc\n"})
    calls: list[list[str]] = []

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    constraints = tmp_path / "core-constraints.txt"

    def fake_constraints() -> Path:
        constraints.write_text("fastapi==0.0.0\n")
        return constraints

    monkeypatch.setattr(cm.subprocess, "run", fake_run)
    monkeypatch.setattr(cm, "_write_core_constraints", fake_constraints)
    monkeypatch.setenv("LATENTFLOW_AUTO_INSTALL_MODULES", "true")
    mods = load()
    assert "--extra-index-url" in mods["inst_idx"]["install"]["error"]
    assert mods["inst_idx"]["status"] == "loaded"
    assert len(calls) == 1  # only inst_ok reached pip
    assert calls[0][calls[0].index("-c") + 1] == str(constraints)
    assert mods["inst_ok"]["install"]["ok"] is True
    assert not constraints.exists()  # temporary constraints file removed after the install


def test_b9_install_timeout_and_crash_never_raise(modroot, monkeypatch) -> None:
    root, load = modroot
    write_module(root, "inst_t", init="", files={"requirements.txt": "x\n"})
    monkeypatch.setenv("LATENTFLOW_AUTO_INSTALL_MODULES", "true")

    def timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 300)

    monkeypatch.setattr(cm.subprocess, "run", timeout)
    rec = load()["inst_t"]
    assert rec["status"] == "loaded" and "timed out" in rec["install"]["error"]

    def crash(cmd, **kw):
        raise OSError("no pip")

    monkeypatch.setattr(cm.subprocess, "run", crash)
    rec = load()["inst_t"]
    assert rec["status"] == "loaded" and "no pip" in rec["install"]["error"]
    assert rec["install"]["require_hashes"] is False


# ----------------------------------------------------------------------------- B10


def test_b10_static_headers(modroot) -> None:
    root, load = modroot
    write_module(
        root,
        "static_mod",
        init="",
        files={
            "assets/static_node.svg": "<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>",
            "web/index.js": "export function setup() {}\n",
            "web/panel.html": "<p>x</p>",
            "web/icon.svg": "<svg/>",
        },
    )
    load()
    client = TestClient(make_app())
    asset = client.get("/api/custom-modules/asset/static_node")
    assert asset.status_code == 200
    assert asset.headers["x-content-type-options"] == "nosniff"
    assert asset.headers["content-security-policy"] == cm.ASSET_CSP
    assert asset.headers["content-type"].startswith("image/svg+xml")
    js = client.get("/api/custom-modules/web/static_mod/index.js")
    assert js.headers["x-content-type-options"] == "nosniff"
    assert "javascript" in js.headers["content-type"]
    assert "content-security-policy" not in js.headers
    html = client.get("/api/custom-modules/web/static_mod/panel.html")
    assert html.headers["content-security-policy"] == cm.WEB_HTML_CSP
    assert "allow-same-origin" not in html.headers["content-security-policy"]
    svg = client.get("/api/custom-modules/web/static_mod/icon.svg")
    assert svg.headers["content-security-policy"] == cm.ASSET_CSP


def _symlink(link: Path, target: Path) -> None:
    try:
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported")


def test_b10_symlinks_leaving_the_module_are_ignored(modroot, tmp_path) -> None:
    root, load = modroot
    secret_dir = tmp_path / "outside"
    secret_dir.mkdir()
    (secret_dir / "secret.svg").write_text("<svg>secret</svg>")
    (secret_dir / "secret.json").write_text('{"nodes": [], "name": "leak"}')
    (secret_dir / "pt.json").write_text('{"nodes": {"leak": "vazou"}}')
    (secret_dir / "secret.js").write_text("leak")
    mod = write_module(root, "linky", init="", files={"web/index.js": "export function setup() {}\n"})
    _symlink(mod / "assets" / "leak_node.svg", secret_dir / "secret.svg")
    _symlink(mod / "templates" / "leak.json", secret_dir / "secret.json")
    _symlink(mod / "locales" / "pt.json", secret_dir / "pt.json")
    _symlink(mod / "web" / "leak.js", secret_dir / "secret.js")
    mod2 = write_module(root, "linky_dir", init="")
    _symlink(mod2 / "assets", secret_dir)
    load()
    assert cm.get_custom_module_asset("leak_node") is None
    assert cm.get_custom_module_asset("secret") is None
    assert cm.get_custom_module_templates() == []
    assert cm.get_custom_module_locales() == {}
    assert cm.resolve_custom_module_web_file("linky", "leak.js") is None
    assert cm.resolve_custom_module_web_file("linky", "index.js") is not None


# ----------------------------------------------------------------------------- B11


def test_b11_payload_has_api_version(modroot) -> None:
    root, load = modroot
    load()
    body = TestClient(make_app()).get("/api/custom-modules").json()
    assert body["api_version"] == cm.PLUGIN_API_VERSION == "1.0"


@pytest.mark.parametrize(
    "tool,status",
    [
        ('api_version = "1"\nrequires_latentflow = ">=1.0"', "loaded"),
        ("api_version = 1", "loaded"),
        ('requires_latentflow = ">=999.0"', "incompatible"),
        ('requires_latentflow = ">=1.0,<1.0"', "incompatible"),
        ('requires_latentflow = "~=1.0"', "incompatible"),
        ('api_version = "2"', "incompatible"),
        ('api_version = "1.9"', "incompatible"),
    ],
)
def test_b11_compatibility_gate(modroot, tool: str, status: str) -> None:
    root, load = modroot
    marker = root.parent / "compat.ran"
    write_module(
        root,
        "compat",
        init=f"from pathlib import Path\nPath({str(marker)!r}).write_text('x')\n",
        pyproject=f"[project]\nname = 'compat'\n\n[tool.latentflow]\n{tool}\n",
    )
    rec = load()["compat"]
    assert rec["status"] == status
    assert marker.exists() == (status == "loaded")
    if status == "incompatible":
        assert rec["error"]


def test_b11_version_satisfies() -> None:
    assert cm.version_satisfies("1.0.20", ">=1.0.20")[0]
    assert cm.version_satisfies("1.0.20", ">1.0.3,<2")[0]
    assert not cm.version_satisfies("1.0.20", ">=1.0.21")[0]
    assert cm.version_satisfies("1.0.20", "==1.0.20")[0]
    assert not cm.version_satisfies("1.0.20", "!=1.0.20")[0]
    assert not cm.version_satisfies("1.0.20", "banana")[0]
    assert cm.version_satisfies("1.0", ">=1.0.0")[0]


# ----------------------------------------------------------------------------- B12


def test_b12_repeated_force_reload_is_clean(modroot) -> None:
    root, load = modroot
    write_module(
        root,
        "reloader",
        init=simple_router_module(
            "/api/custom-modules/reloader",
            extra="register_ui_extension(UIExtensionSpec(id='reloader_btn', title='R'))\n",
        ),
        files={
            "templates/t.json": '{"nodes": []}',
            "locales/pt.json": '{"nodes": {"a": "b"}}',
            "assets/reload_node.svg": "<svg/>",
            "web/index.js": "export function setup() {}\n",
        },
    )

    def snapshot() -> tuple:
        return (
            len(cm.get_custom_module_routers()),
            len(cm.get_custom_module_ui_extensions()),
            len(cm.get_custom_module_templates()),
            dict(cm.get_custom_module_locales()),
            len(cm.get_loaded_custom_modules()),
            cm.get_loaded_custom_modules()[0]["warnings"],
        )

    load()
    first = snapshot()
    first_module = sys.modules[cm.module_key_for("reloader")]
    for _ in range(3):
        load()
    assert snapshot() == first
    assert sys.modules[cm.module_key_for("reloader")] is not first_module
    (root / "reloader" / "__init__.py").write_text("raise RuntimeError('now broken')\n")
    load()
    assert cm.get_custom_module_routers() == [] and cm.get_custom_module_templates() == []
    assert cm.module_key_for("reloader") not in sys.modules
