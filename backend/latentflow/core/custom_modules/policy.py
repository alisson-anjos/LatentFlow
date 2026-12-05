"""Route policy for custom-module routers, and the operator setting it reads.

* A module's routes live under ``/api/custom-modules/<folder>/`` (``_`` and ``-`` interchangeable
  in ``<folder>``). A folder named like a core endpoint (``locales``, ``asset``) has no namespace.
* Core routes always win: a route that collides with or pattern-captures a core route is refused.
* Two modules cannot claim overlapping routes; the first loaded wins.
* An operator may list module folders in ``LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES``
  (comma-separated). Those may declare any ``/api/`` route, and one with the same method and path
  as a core route replaces it.
* No module may declare a route outside ``/api/`` (the auth middleware only guards ``/api/*``),
  a route answering an auth-exempt path (``PUBLIC_API_PATHS``), or a websocket route (the HTTP
  auth middleware does not see websockets).

These are pure checks; ``routes.py`` applies them when mounting.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from latentflow.core.auth import PUBLIC_API_PATHS

MODULE_API_PREFIX = "/api/custom-modules/"
CORE_NAMESPACES = frozenset({"locales", "asset"})
OVERRIDES_ENV = "LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES"


def core_route_overrides() -> frozenset[str]:
    """Module folders the operator lets declare routes outside their namespace and replace core routes."""
    return frozenset(x.strip() for x in os.environ.get(OVERRIDES_ENV, "").split(",") if x.strip())


def module_namespaces(folder: str) -> frozenset[str]:
    names = {folder, folder.replace("_", "-"), folder.replace("-", "_")}
    return frozenset(names - CORE_NAMESPACES)


@dataclass(frozen=True)
class RouteInfo:
    path: str
    methods: frozenset[str]  # "*" for mounts (any method), "WEBSOCKET" for websocket routes
    regex: re.Pattern[str]

    def keys(self) -> list[tuple[str, str]]:
        return [(m, self.path) for m in sorted(self.methods)]

    def label(self) -> str:
        return f"{','.join(sorted(self.methods))} {self.path}"


def _flatten(routes: list[Any]) -> list[Any]:
    """Every effective route, with included routers expanded. Recent FastAPI no longer copies an
    included router's routes into the parent: it appends one lazy entry with no path of its own,
    and ``iter_route_contexts`` yields its effective routes (prefix applied)."""
    try:
        from fastapi.routing import iter_route_contexts
    except ImportError:  # older FastAPI: include_router already copied the routes
        return list(routes)
    return list(iter_route_contexts(list(routes)))


def route_infos(routes: list[Any]) -> list[RouteInfo]:
    from starlette.routing import Mount, WebSocketRoute, compile_path

    out = []
    for route in _flatten(routes):
        path = getattr(route, "path", None)
        if not isinstance(path, str):
            continue
        original = getattr(route, "original_route", None) or route
        if isinstance(original, WebSocketRoute):
            methods = frozenset({"WEBSOCKET"})
        elif isinstance(original, Mount):
            methods = frozenset({"*"})
        else:
            methods = frozenset(str(m).upper() for m in (getattr(route, "methods", None) or ())) or frozenset({"*"})
        regex = getattr(route, "path_regex", None) or compile_path(path)[0]
        out.append(RouteInfo(path, methods, regex))
    return out


def _methods_overlap(a: frozenset[str], b: frozenset[str]) -> bool:
    if "WEBSOCKET" in a or "WEBSOCKET" in b:
        return "WEBSOCKET" in a and "WEBSOCKET" in b
    return "*" in a or "*" in b or bool(a & b)


def _overlaps(a: RouteInfo, b: RouteInfo) -> bool:
    """True when ``a`` and ``b`` could answer the same request (same path, or one's pattern matches the other)."""
    if not _methods_overlap(a.methods, b.methods):
        return False
    return a.path == b.path or bool(a.regex.match(b.path)) or bool(b.regex.match(a.path))


def _in_namespace(path: str, folder: str) -> bool:
    for ns in module_namespaces(folder):
        base = MODULE_API_PREFIX + ns
        if path == base or path.startswith(base + "/"):
            return True
    return False


def check_router(
    folder: str,
    routes: list[RouteInfo],
    core: list[RouteInfo],
    claimed: dict[RouteInfo, str],
) -> tuple[list[str], set[tuple[str, str]]]:
    """Check one module router against the policy.

    ``core`` are the core routes, ``claimed`` the routes earlier modules mounted (route -> folder).
    Returns ``(errors, replaced)``: any error refuses the whole router; ``replaced`` are the core
    ``(method, path)`` keys an operator-approved module replaces."""
    override = folder in core_route_overrides()
    core_keys = {k for c in core for k in c.keys()}
    errors: list[str] = []
    replaced: set[tuple[str, str]] = set()
    for r in routes:
        public = next((p for p in sorted(PUBLIC_API_PATHS) if r.path == p or r.regex.match(p)), None)
        if not r.path.startswith("/api/"):
            errors.append(f"{r.path!r} is outside /api/")
        elif public:
            errors.append(f"{r.path!r} would answer {public!r}, which is exempt from authentication")
        elif "WEBSOCKET" in r.methods:
            errors.append(f"websocket route {r.path!r} is not covered by authentication")
        elif not override and not _in_namespace(r.path, folder):
            names = sorted(module_namespaces(folder))
            where = " or ".join(f"{MODULE_API_PREFIX}{n}/" for n in names) if names else "nowhere (the folder name is reserved by core)"
            errors.append(f"{r.path!r} is outside the module namespace: routes must live under {where}")
        else:
            hit = None if override else next((c for c in core if _overlaps(r, c)), None)
            if hit is not None:
                errors.append(f"{r.label()} would shadow core route {hit.label()} (allow with {OVERRIDES_ENV})")
                continue
            if override:
                replaced.update(set(r.keys()) & core_keys)
            other = next(((c, f) for c, f in claimed.items() if f != folder and _overlaps(r, c)), None)
            if other is not None:
                errors.append(f"{r.label()} overlaps {other[0].label()} of module {other[1]!r}, loaded first")
    return errors, replaced
