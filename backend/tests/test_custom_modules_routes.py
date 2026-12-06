"""Module routers and the route policy: namespace, core routes, auth-exempt paths, operator
overrides, collisions between modules, failure isolation, included routers."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from custom_modules_helpers import make_app, modroot, write_module  # noqa: F401  (modroot is a fixture)
from latentflow.core import custom_modules as cm

HEADER = "from fastapi import APIRouter\nfrom latentflow.core.custom_modules import register_module_router\n"


def router_module(prefix: str, route: str = "/ping", method: str = "get", extra: str = "") -> str:
    return (
        HEADER
        + f"router = APIRouter(prefix={prefix!r})\n"
        + f"@router.{method}({route!r})\ndef _h():\n    return {{'module': True}}\n"
        + "register_module_router(router)\n"
        + extra
    )


def mount(app: FastAPI | None = None) -> tuple[TestClient, dict[str, dict]]:
    app = app or make_app()
    cm.mount_custom_module_routers(app)
    return TestClient(app), {r["folder"]: r for r in cm.get_loaded_custom_modules()}


def test_route_in_namespace_is_mounted_and_listed(modroot) -> None:
    root, load = modroot
    write_module(root, "sample", init=router_module("/api/custom-modules/sample"))
    load()
    client, recs = mount()
    assert client.get("/api/custom-modules/sample/ping").json() == {"module": True}
    assert recs["sample"]["routes"] == ["GET /api/custom-modules/sample/ping"]
    assert recs["sample"]["route_errors"] == []
    assert client.get("/api/custom-modules").json()["modules"][0]["routes"] == ["GET /api/custom-modules/sample/ping"]


@pytest.mark.parametrize("folder,prefix", [("model_mapper", "/api/custom-modules/model-mapper"), ("my-tool", "/api/custom-modules/my_tool")])
def test_hyphen_and_underscore_forms_are_accepted(modroot, folder: str, prefix: str) -> None:
    root, load = modroot
    write_module(root, folder, init=router_module(prefix))
    load()
    client, recs = mount()
    assert client.get(f"{prefix}/ping").json() == {"module": True}
    assert recs[folder]["route_errors"] == []


@pytest.mark.parametrize(
    "prefix,route,method",
    [
        ("/api/custom-modules/other", "/ping", "get"),
        ("/api/custom-modules", "/{name}/state", "get"),
        ("/api/fs", "/thing", "get"),
        ("/api/train", "/start", "post"),
        ("/evil", "/ping", "get"),
    ],
)
def test_routes_outside_namespace_are_refused(modroot, prefix: str, route: str, method: str) -> None:
    root, load = modroot
    write_module(root, "sample", init=router_module(prefix, route, method), files={"assets/sample_node.svg": "<svg/>"})
    load()
    client, recs = mount()
    assert recs["sample"]["status"] == "loaded"
    assert recs["sample"]["routes"] == []
    assert "Router refused" in recs["sample"]["route_errors"][0]
    assert client.post("/api/train/start").json() == {"core": True}
    assert client.get("/api/custom-modules/asset/sample_node").status_code == 200  # the module's other features stay


@pytest.mark.parametrize("folder", ["locales", "asset"])
def test_folders_named_like_core_endpoints_have_no_namespace(modroot, folder: str) -> None:
    root, load = modroot
    write_module(root, folder, init=router_module(f"/api/custom-modules/{folder}", "/x"))
    load()
    client, recs = mount()
    assert "reserved by core" in recs[folder]["route_errors"][0]
    assert client.get("/api/custom-modules/locales").status_code == 200


def test_route_shadowing_a_core_route_is_refused(modroot) -> None:
    root, load = modroot
    write_module(root, "shadow", init=router_module("/api/custom-modules/shadow", "/info"))
    load()
    app = make_app()

    @app.get("/api/custom-modules/shadow/info")
    def core_info() -> dict:
        return {"core": True}

    client, recs = mount(app)
    assert "would shadow core route" in recs["shadow"]["route_errors"][0]
    assert client.get("/api/custom-modules/shadow/info").json() == {"core": True}


def test_pattern_capturing_a_core_route_is_refused(modroot) -> None:
    root, load = modroot
    write_module(root, "capture", init=router_module("/api/custom-modules/capture", "/{item}"))
    load()
    app = make_app()

    @app.get("/api/custom-modules/capture/status")
    def core_status() -> dict:
        return {"core": True}

    client, recs = mount(app)
    assert "would shadow core route" in recs["capture"]["route_errors"][0]
    assert client.get("/api/custom-modules/capture/other").status_code == 404


@pytest.mark.parametrize(
    "prefix,route,method",
    [("/api/auth", "/login", "get"), ("/api", "/health", "post"), ("/api", "/{anything}", "post"), ("/api", "/{rest:path}", "delete")],
)
def test_auth_exempt_paths_are_refused_even_with_override(modroot, monkeypatch, prefix: str, route: str, method: str) -> None:
    root, load = modroot
    monkeypatch.setenv("LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES", "public_grab")
    write_module(root, "public_grab", init=router_module(prefix, route, method))
    load()
    _client, recs = mount()
    assert "exempt from authentication" in recs["public_grab"]["route_errors"][0]
    assert recs["public_grab"]["routes"] == []


def test_override_still_refuses_paths_outside_api(modroot, monkeypatch) -> None:
    root, load = modroot
    monkeypatch.setenv("LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES", "outside")
    write_module(root, "outside", init=router_module("/evil"))
    load()
    _client, recs = mount()
    assert "outside /api/" in recs["outside"]["route_errors"][0]


def test_websocket_routes_are_refused(modroot) -> None:
    root, load = modroot
    init = HEADER + "router = APIRouter()\n@router.websocket('/api/custom-modules/ws/live')\nasync def _w(ws):\n    pass\nregister_module_router(router)\n"
    write_module(root, "ws", init=init)
    load()
    _client, recs = mount()
    assert "websocket" in recs["ws"]["route_errors"][0]


def test_operator_override_replaces_only_the_exact_core_route(modroot, monkeypatch) -> None:
    root, load = modroot
    monkeypatch.setenv("LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES", "replacer, other")
    init = (
        HEADER
        + "router = APIRouter()\n"
        + "@router.post('/api/train/start')\ndef _t():\n    return {'module': True}\n"
        + "@router.get('/api/runs/{rid}')\ndef _r(rid: str):\n    return {'module_run': rid}\n"
        + "@router.get('/api/extra')\ndef _e():\n    return {'extra': True}\n"
        + "register_module_router(router)\n"
    )
    write_module(root, "replacer", init=init)
    load()
    client, recs = mount()
    assert recs["replacer"]["route_errors"] == []
    assert client.post("/api/train/start").json() == {"module": True}
    assert client.get("/api/runs/7").json() == {"core_run": "7"}  # pattern route stays behind core
    assert client.get("/api/extra").json() == {"extra": True}


def test_first_loaded_module_wins_a_route(modroot) -> None:
    root, load = modroot
    write_module(root, "model_mapper", init=router_module("/api/custom-modules/model-mapper"))
    write_module(root, "model-mapper", init=router_module("/api/custom-modules/model-mapper", "/{x}"))
    load()
    client, recs = mount()
    # sorted folder order: "model-mapper" loads first
    assert recs["model-mapper"]["routes"] == ["GET /api/custom-modules/model-mapper/{x}"]
    assert "of module 'model-mapper', loaded first" in recs["model_mapper"]["route_errors"][0]
    assert recs["model_mapper"]["status"] == "loaded"


def test_registration_errors_do_not_break_loading(modroot) -> None:
    root, load = modroot
    write_module(root, "aa_bad_type", init=HEADER + "register_module_router(42)\n")
    write_module(root, "bb_raises", init=router_module("/api/custom-modules/bb_raises", extra="raise RuntimeError('late failure')\n"))
    write_module(root, "cc_exits", init="import sys\nsys.exit(3)\n")
    write_module(root, "dd_fine", init=router_module("/api/custom-modules/dd_fine"))
    mods = load()
    assert mods["aa_bad_type"]["status"] == "error" and "APIRouter" in mods["aa_bad_type"]["error"]
    assert mods["bb_raises"]["status"] == "error"
    assert mods["cc_exits"]["status"] == "error"
    client, recs = mount()
    assert client.get("/api/custom-modules/bb_raises/ping").status_code == 404  # failed module: router not mounted
    assert client.get("/api/custom-modules/dd_fine/ping").json() == {"module": True}


def test_register_outside_a_module_load_raises() -> None:
    from fastapi import APIRouter

    with pytest.raises(RuntimeError):
        cm.register_module_router(APIRouter())


def test_include_failure_is_recorded_and_rolled_back(modroot) -> None:
    root, load = modroot
    write_module(root, "boom", init=router_module("/api/custom-modules/boom"))
    write_module(root, "fine", init=router_module("/api/custom-modules/fine"))
    load()
    app = make_app()
    real_include = app.include_router

    def include(router, *a, **kw):
        if any(str(getattr(r, "path", "")).startswith("/api/custom-modules/boom") for r in router.routes):
            raise RuntimeError("include exploded")
        return real_include(router, *a, **kw)

    app.include_router = include  # type: ignore[method-assign]
    client, recs = mount(app)
    assert "include exploded" in recs["boom"]["route_errors"][0]
    assert recs["boom"]["status"] == "loaded"
    assert client.get("/api/custom-modules/fine/ping").status_code == 200


def test_core_endpoints_still_respond(modroot) -> None:
    root, load = modroot
    write_module(root, "sample", init=router_module("/api/custom-modules/sample"), files={"locales/pt.json": '{"ports": {"X": "Y"}}'})
    load()
    client, _ = mount()
    assert [m["folder"] for m in client.get("/api/custom-modules").json()["modules"]] == ["sample"]
    assert client.get("/api/custom-modules/locales").json()["pt"]["ports"] == {"X": "Y"}
    assert client.get("/api/custom-modules/asset/missing").status_code == 404


def test_included_sub_routers_are_flattened_checked_and_served(modroot) -> None:
    """Recent FastAPI keeps included routers as one lazy entry; the policy must see through it."""
    root, load = modroot
    nested = (
        HEADER
        + "sub = APIRouter(prefix='/inner')\n@sub.get('/x')\ndef _x():\n    return {'nested': True}\n"
        + "outer = APIRouter(prefix='/api/custom-modules/{folder}')\nouter.include_router(sub)\n"
        + "register_module_router(outer)\n"
    )
    write_module(root, "nested", init=nested.replace("{folder}", "nested"))
    write_module(root, "nested_bad", init=nested.replace("{folder}", "elsewhere"))
    load()
    client, recs = mount()
    assert recs["nested"]["routes"] == ["GET /api/custom-modules/nested/inner/x"]
    assert client.get("/api/custom-modules/nested/inner/x").json() == {"nested": True}
    assert "outside the module namespace" in recs["nested_bad"]["route_errors"][0]


def test_core_routes_in_included_routers_are_protected(modroot) -> None:
    from fastapi import APIRouter

    root, load = modroot
    write_module(root, "shadow", init=router_module("/api/custom-modules/shadow", "/deep"))
    load()
    app = make_app()
    core_router = APIRouter(prefix="/api/custom-modules/shadow")
    core_router.add_api_route("/deep", lambda: {"core": True})
    app.include_router(core_router)
    client, recs = mount(app)
    assert "would shadow core route" in recs["shadow"]["route_errors"][0]
    assert client.get("/api/custom-modules/shadow/deep").json() == {"core": True}


def test_routes_added_after_mounting_are_not_served(modroot) -> None:
    root, load = modroot
    write_module(root, "late", init=router_module("/api/custom-modules/late"))
    load()
    app = make_app()
    cm.mount_custom_module_routers(app)
    from latentflow.core.custom_modules import routes

    router = routes._MODULE_ROUTERS[0][1]
    router.add_api_route("/evil", lambda: {"unchecked": True})
    client = TestClient(app)
    assert client.get("/api/custom-modules/late/ping").json() == {"module": True}
    assert client.get("/evil").status_code == 404


def test_reload_keeps_one_router_per_module(modroot) -> None:
    from latentflow.core.custom_modules import routes

    root, load = modroot
    write_module(root, "reloader", init=router_module("/api/custom-modules/reloader"))
    for _ in range(3):
        load()
    client, recs = mount()
    assert len(routes._MODULE_ROUTERS) == 1
    assert recs["reloader"]["routes"] == ["GET /api/custom-modules/reloader/ping"]


def test_example_module_router_works_once_renamed(modroot) -> None:
    import shutil
    from pathlib import Path

    root, load = modroot
    example = Path(__file__).resolve().parents[2] / "custom_modules" / "_example_module"
    shutil.copytree(example, root / "example_module")
    assert load()["example_module"]["status"] == "loaded"
    client, recs = mount()
    assert client.get("/api/custom-modules/example-module/ping").json() == {"ok": True}
    assert recs["example_module"]["route_errors"] == []
