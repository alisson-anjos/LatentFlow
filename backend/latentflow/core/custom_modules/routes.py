"""HTTP side of custom modules: the core ``/api/custom-modules*`` endpoints, and module routers.

A module calls ``register_module_router(router)`` from its ``__init__.py``. ``main.py`` calls
``mount_custom_module_routers(app)`` after every core route exists; each router is checked
against ``policy.py`` there. A refused router is listed in the module's ``route_errors`` and
logged; the module keeps everything else it loaded.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse

from . import discovery
from .assets import ASSET_HEADERS, get_custom_module_asset, get_custom_module_locales
from .policy import RouteInfo, check_router, route_infos

logger = logging.getLogger("latentflow.custom_modules")

# (module record, router) in registration order. Keeping the record object (not the folder name)
# means routers of a module that later failed, or of an earlier load, are never mounted.
_MODULE_ROUTERS: list[tuple[dict[str, Any], APIRouter]] = []


def create_custom_modules_router() -> APIRouter:
    core = APIRouter()

    @core.get("/api/custom-modules")
    def list_custom_modules() -> dict:
        return {"modules": discovery.get_loaded_custom_modules()}

    @core.get("/api/custom-modules/locales")
    def list_custom_module_locales() -> dict:
        return get_custom_module_locales()

    @core.get("/api/custom-modules/asset/{node_type}")
    def get_custom_module_node_asset(node_type: str):
        asset = get_custom_module_asset(node_type)
        if not asset or not asset.is_file():
            raise HTTPException(status_code=404, detail="Custom node asset not found.")
        return FileResponse(str(asset), headers=ASSET_HEADERS)

    return core


def register_module_router(router: APIRouter) -> APIRouter:
    """Register a FastAPI router from a custom module's ``__init__.py``. Its routes must live
    under ``/api/custom-modules/<folder>/``; they are checked and mounted at startup."""
    record = discovery.loading_module_record()
    if record is None:
        raise RuntimeError("register_module_router must be called while a custom module is loading")
    if not isinstance(router, APIRouter):
        raise TypeError(f"register_module_router expects a fastapi.APIRouter, got {type(router).__name__}")
    _MODULE_ROUTERS.append((record, router))
    return router


def _current_routers() -> list[tuple[dict[str, Any], APIRouter]]:
    """Routers of modules that are loaded now; drops the rest."""
    live = {id(r) for r in discovery.get_loaded_custom_modules() if r.get("status") == "loaded"}
    _MODULE_ROUTERS[:] = [(rec, r) for rec, r in _MODULE_ROUTERS if id(rec) in live]
    return list(_MODULE_ROUTERS)


def _include(app: FastAPI, entries: list[Any], front: bool) -> None:
    """Include ``entries`` through a fresh router (later changes to the module's router are not
    served unchecked), at the end of the app routes or in front of them."""
    snapshot = APIRouter()
    snapshot.routes.extend(entries)
    start = len(app.router.routes)
    app.include_router(snapshot)
    if front:
        added = app.router.routes[start:]
        del app.router.routes[start:]
        app.router.routes[0:0] = added
    _routes_changed(app)


def _routes_changed(app: FastAPI) -> None:
    # Recent FastAPI caches the effective route list; edits made in place must invalidate it.
    mark = getattr(app.router, "_mark_routes_changed", None)
    if callable(mark):
        mark()


def mount_custom_module_routers(app: FastAPI) -> None:
    """Mount every loaded module's routers on ``app``. Call after all core routes are declared."""
    core = route_infos(app.router.routes)
    claimed: dict[RouteInfo, str] = {}
    for rec in discovery.get_loaded_custom_modules():
        rec["routes"], rec["route_errors"] = [], []
    for rec, router in _current_routers():
        folder = rec["folder"]
        before = list(app.router.routes)
        try:
            entries = list(router.routes)  # check and mount the same list
            routes = route_infos(entries)
            errors, replaced = check_router(folder, routes, core, claimed)
            if errors:
                rec["route_errors"].append("Router refused: " + "; ".join(errors))
                logger.warning("[custom_modules] %s: router refused: %s", folder, "; ".join(errors))
                continue
            replacing = [e for e in entries if any(set(r.keys()) & replaced for r in route_infos([e]))]
            if replacing:
                _include(app, replacing, front=True)
                logger.warning("[custom_modules] %s replaces core route(s) %s (operator override)", folder, sorted(replaced))
            _include(app, [e for e in entries if not any(e is x for x in replacing)], front=False)
        except Exception as exc:
            app.router.routes[:] = before
            _routes_changed(app)
            rec["route_errors"].append(f"Router could not be mounted: {exc}")
            logger.warning("[custom_modules] %s: router could not be mounted: %s", folder, exc)
            continue
        for r in routes:
            claimed[r] = folder
        rec["routes"].extend(r.label() for r in routes)
