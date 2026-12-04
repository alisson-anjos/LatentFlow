"""Community ``custom_modules/`` loader and the plugin integration contract.

Trust model (read this before installing a module)
--------------------------------------------------
* A module's Python code (``__init__.py`` and anything it imports) runs inside the
  LatentFlow backend process with the same privileges as LatentFlow itself.
* A module's ``web/index.js`` is ``import()``ed into the Studio page and runs with the
  same privileges as the Studio UI (it can call every authenticated ``/api/*`` route).
* Installing a module therefore means running its code. Nothing in this file sandboxes
  module code; only install modules you trust.

What this loader does guarantee (hardening targets):
  (a) data-only content (assets, templates, locales, HTML panels) never gains code
      execution on the Studio origin: assets and panels are served with ``nosniff`` and a
      sandboxing ``Content-Security-Policy``, locales and templates are type-checked before
      the Studio sees them, and symlinks that leave the module are ignored. Caveat: a template
      is a workflow, and running a workflow runs its nodes with the parameters the template
      carries. Review a module's templates before running them;
  (b) one module cannot hijack another module or core by accident: routes are mounted after
      every core route, ``(method, path)`` collisions and path patterns that would capture
      another module's routes are rejected, auth-exempt and reserved paths cannot be claimed,
      and UI extension ids are owned by the module that registered them first. (Module Python
      runs with full privileges, so this is a contract for well-behaved modules, not a sandbox.)
      Modules written before plugin API 1.0 (no ``api_version``) keep their old ability to
      replace core routes they collide with, with a deprecation warning, unless the operator
      sets ``LATENTFLOW_MODULE_STRICT_ROUTES=true``;
  (c) a broken module never crashes or blanks the Studio: every per-module step is isolated
      and a failure only marks that module ``error`` and rolls back what it registered;
  (d) operators have kill switches (``LATENTFLOW_DISABLE_CUSTOM_MODULES``,
      ``LATENTFLOW_DISABLED_MODULES``, ``LATENTFLOW_MODULE_ALLOWLIST``,
      ``LATENTFLOW_MODULE_STRICT_ROUTES``);
  (e) the contract is versioned (``PLUGIN_API_VERSION``) and record / payload keys are only
      ever added, never removed, so core refactors do not silently break modules.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import tomllib
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from latentflow.core.auth import PUBLIC_API_PATHS  # single source of truth for auth-exempt paths

logger = logging.getLogger("latentflow.custom_modules")

# Version of the module-facing contract (registration API, pyproject keys, record and
# payload keys, served URL layout). Bump the minor for additive changes, the major for
# anything that can break an existing module.
PLUGIN_API_VERSION = "1.0"

WEB_URL_PREFIX = "/api/custom-modules/web/"
ASSET_URL_PREFIX = "/api/custom-modules/asset/"
MODULE_API_PREFIX = "/api/custom-modules/"
RESERVED_EXACT_PATHS = frozenset(
    {
        "/api/custom-modules",
        "/api/custom-modules/",
        "/api/custom-modules/locales",
        "/api/custom-modules/asset",
        "/api/custom-modules/web",
    }
)
RESERVED_PREFIXES = (ASSET_URL_PREFIX, WEB_URL_PREFIX)
# Content-Security-Policy for module assets (node artwork) and non-HTML web files: an SVG
# opened directly in a tab must not be able to run script on the Studio origin.
ASSET_CSP = "default-src 'none'; style-src 'unsafe-inline'; sandbox"
# HTML panels served from web/ run in an opaque origin (no allow-same-origin), so even a
# panel's own script cannot read Studio cookies, storage or the parent page.
WEB_HTML_CSP = "sandbox allow-scripts allow-forms"

UI_SLOTS = frozenset({"topbar", "settings", "inspector"})
DEFAULT_ACCENT = "#38bdf8"
DEFAULT_MAX_WIDTH = "1040px"
DEFAULT_ICON = "plug"

_FOLDER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_FOLDER_MAX_LEN = 100
_UI_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_UI_ID_MAX_LEN = 64
_TITLE_MAX_LEN = 80
_SUBTITLE_MAX_LEN = 240
_ICON_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
_HEX_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_CSS_LEN_RE = re.compile(r"^\d{1,4}(?:\.\d{1,3})?(?:px|rem|em|vw|vh|%)$")
_URL_MAX_LEN = 2048
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_NODE_TYPES_MAX = 64
_NODE_TYPE_MAX_LEN = 128
_DEPS_MAX = 200
_DEP_MAX_LEN = 500
_LOCALE_LANG_RE = re.compile(r"^[a-z]{2,3}(?:[-_][a-z0-9]{2,8})?$")
_LOCALE_MAX_ENTRIES = 2000
_LOCALE_KEY_MAX_LEN = 200
_LOCALE_VALUE_MAX_LEN = 2000
# "description" is accepted next to "desc" because existing modules ship it.
_LOCALE_NODE_FIELDS = frozenset({"title", "desc", "description"})
# Languages the Studio ships translations for (frontend/src/i18n/locales). A module may add
# core node titles for other languages, but not replace these.
_CORE_LOCALES = frozenset({"en", "pt", "es", "ru", "zh"})
_ASSET_EXTS = frozenset({".svg", ".gif", ".webp", ".png", ".jpg", ".jpeg"})
_HTML_EXTS = frozenset({".html", ".htm", ".xhtml"})
_SCRIPT_EXTS = frozenset({".js", ".mjs"})
_NO_CSP_WEB_EXTS = _SCRIPT_EXTS | {".css", ".map"}

# Stable keys of each module record and of the GET /api/custom-modules payload. Keys may
# be added; removing one is a breaking change (see tests/test_custom_modules_contract.py).
RECORD_KEYS = (
    "folder", "name", "version", "description", "path", "has_requirements", "has_pyproject",
    "status", "error", "templates_loaded", "locales_loaded", "assets_loaded", "asset_types",
    "web_entry", "ui_extensions", "warnings", "api_version", "requires_latentflow",
    "declared_dependencies", "install", "routes", "has_python_entry", "disabled_reason",
)
PAYLOAD_KEYS = ("modules", "ui_extensions", "asset_types", "api_version")

STATUS_LOADED = "loaded"
STATUS_MISSING_DEPENDENCY = "missing_dependency"
STATUS_ERROR = "error"
STATUS_DISABLED = "disabled"
STATUS_INCOMPATIBLE = "incompatible"


@dataclass
class UIExtensionSpec:
    """Declarative UI extension registered by a custom module."""

    id: str
    title: str
    subtitle: str = ""
    icon: str = "plug"
    accent: str = "#38bdf8"
    slot: str = "topbar"  # "topbar" | "settings" | "inspector"
    panel_url: str = ""
    script_url: str = ""
    node_types: list[str] = field(default_factory=list)
    max_width: str = "1040px"
    module_folder: str = ""


class ModulePolicyError(Exception):
    """A module violated the integration contract (route policy, compatibility, ...)."""


_LOADED_MODULES: list[dict[str, Any]] = []
_CUSTOM_TEMPLATES: list[dict[str, Any]] = []
_CUSTOM_LOCALES: dict[str, dict[str, Any]] = {}
_CUSTOM_ASSETS: dict[str, Path] = {}
_MODULE_ROUTERS: list[tuple[str, Any]] = []
_UI_EXTENSIONS: list[UIExtensionSpec] = []
_WEB_DIRS: dict[str, Path] = {}
# Per-folder staging, merged into the aggregates above by _rebuild_aggregates() so a module
# can be rolled back without leaving anything behind.
_MODULE_TEMPLATES: dict[str, list[dict[str, Any]]] = {}
_MODULE_LOCALES: dict[str, dict[str, dict[str, Any]]] = {}
_MODULE_ASSETS: dict[str, dict[str, Path]] = {}
_MODULE_KEYS: dict[str, str] = {}
_MODULE_WARNINGS: dict[str, list[str]] = {}
_ACTIVE_LOADING_FOLDER: str = ""
_INITIALIZED = False


# --------------------------------------------------------------------------- helpers


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name: str) -> list[str]:
    return [x.strip() for x in os.environ.get(name, "").split(",") if x.strip()]


def _warn(folder: str, message: str) -> None:
    bucket = _MODULE_WARNINGS.setdefault(folder or "custom", [])
    if message not in bucket:
        bucket.append(message)
    logger.warning("[custom_modules] %s: %s", folder or "custom", message)


def _record_for(folder: str) -> dict[str, Any] | None:
    for rec in _LOADED_MODULES:
        if rec.get("folder") == folder:
            return rec
    return None


def _is_inside(child: Path, root: Path) -> bool:
    try:
        return child == root or child.is_relative_to(root)
    except (OSError, ValueError):
        return False


def _safe_subdir(mod_dir: Path, name: str) -> Path | None:
    """``mod_dir/name`` resolved, only if it is a directory that stays inside the module."""
    sub = mod_dir / name
    try:
        if not sub.is_dir():
            return None
        resolved = sub.resolve()
        return resolved if _is_inside(resolved, mod_dir.resolve()) else None
    except OSError:
        return None


def _safe_files(directory: Path, pattern: str) -> list[Path]:
    """Files matching ``pattern`` whose resolved target stays inside ``directory``
    (``directory`` must already be resolved). Symlinks leaving the directory are skipped."""
    out: list[Path] = []
    try:
        candidates = sorted(directory.glob(pattern))
    except OSError:
        return out
    for f in candidates:
        try:
            resolved = f.resolve()
            if resolved.is_file() and _is_inside(resolved, directory):
                out.append(resolved)
        except OSError:
            continue
    return out


def module_key_for(folder: str) -> str:
    """``sys.modules`` key a module folder is imported under."""
    return "latentflow_custom_" + re.sub(r"[^A-Za-z0-9_]", "_", folder)


def _purge_sys_modules(key: str) -> None:
    for name in [n for n in sys.modules if n == key or n.startswith(key + ".")]:
        sys.modules.pop(name, None)


def _version_tuple(text: str) -> tuple[int, ...] | None:
    m = re.match(r"^\s*v?(\d+(?:\.\d+)*)", str(text))
    if not m:
        return None
    return tuple(int(p) for p in m.group(1).split("."))


def _cmp_versions(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    n = max(len(a), len(b))
    pa, pb = a + (0,) * (n - len(a)), b + (0,) * (n - len(b))
    return (pa > pb) - (pa < pb)


def version_satisfies(current: str, requirement: str) -> tuple[bool, str]:
    """Minimal specifier check (``>=1.0.20``, ``>=1.0,<2``, ``==1.0.20``, ``!=1.0.3``).

    Returns ``(ok, reason)``. No external dependency; pre-release suffixes are ignored."""
    cur = _version_tuple(current)
    if cur is None:
        return False, f"cannot parse LatentFlow version {current!r}"
    clauses = [c.strip() for c in str(requirement).split(",") if c.strip()]
    if not clauses:
        return False, f"empty requirement {requirement!r}"
    for clause in clauses:
        m = re.match(r"^(>=|<=|==|!=|>|<)?\s*(.+)$", clause)
        if not m:
            return False, f"cannot parse requirement {clause!r}"
        op = m.group(1) or "=="
        want = _version_tuple(m.group(2))
        if want is None or not re.match(r"^v?\d+(?:\.\d+)*\s*$", m.group(2).strip()):
            return False, f"cannot parse requirement {clause!r}"
        c = _cmp_versions(cur, want)
        ok = {
            ">=": c >= 0, "<=": c <= 0, ">": c > 0, "<": c < 0, "==": c == 0, "!=": c != 0,
        }[op]
        if not ok:
            return False, f"requires LatentFlow {requirement}, running {current}"
    return True, ""


def _latentflow_version() -> str:
    try:
        from latentflow import __version__

        return str(__version__)
    except Exception:  # pragma: no cover - package metadata always present in practice
        return "0"


# --------------------------------------------------------------------------- metadata


def _str_list(value: Any, limit: int = _DEPS_MAX, max_len: int = _DEP_MAX_LEN) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        return []
    return [str(v)[:max_len] for v in value[:limit] if isinstance(v, (str, int, float))]


def _read_pyproject_meta(mod_dir: Path) -> dict[str, Any]:
    pp = mod_dir / "pyproject.toml"
    if not pp.is_file():
        return {}
    try:
        data = tomllib.loads(pp.read_text(encoding="utf-8"))
        proj = data.get("project") if isinstance(data.get("project"), dict) else {}
        tool = data.get("tool") if isinstance(data.get("tool"), dict) else {}
        lf_tool = tool.get("latentflow") if isinstance(tool.get("latentflow"), dict) else {}
        api_version = lf_tool.get("api_version")
        requires = lf_tool.get("requires_latentflow")
        return {
            "name": str(proj.get("name") or mod_dir.name),
            "version": str(proj.get("version") or "0.1.0"),
            "description": str(proj.get("description") or ""),
            "dependencies": _str_list(proj.get("dependencies")),
            "ui": lf_tool.get("ui") or [],
            "api_version": None if api_version is None else str(api_version),
            "requires_latentflow": None if requires is None else str(requires),
        }
    except Exception as exc:
        logger.warning("[custom_modules] Could not parse %s: %s", pp, exc)
        return {"_parse_error": f"Could not parse pyproject.toml: {exc}"}


def _read_requirements_lines(mod_dir: Path) -> list[str]:
    """requirements.txt lines read as text only (never executed), for operator audit."""
    req = mod_dir / "requirements.txt"
    try:
        if not req.is_file():
            return []
        lines = []
        for raw in req.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if line and not line.startswith("#"):
                lines.append(line[:_DEP_MAX_LEN])
            if len(lines) >= _DEPS_MAX:
                break
        return lines
    except OSError:
        return []


def check_compatibility(meta: dict[str, Any]) -> str | None:
    """Return an error message if the module declares an unmet contract requirement."""
    api_version = meta.get("api_version")
    if api_version is not None:
        want = _version_tuple(api_version)
        have = _version_tuple(PLUGIN_API_VERSION)
        if want is None:
            return f"Unparseable [tool.latentflow] api_version {api_version!r}."
        if have is None or want[0] != have[0]:
            return (
                f"Module targets plugin API {api_version}, this LatentFlow provides "
                f"{PLUGIN_API_VERSION} (major versions differ)."
            )
        if _cmp_versions(want, have) > 0:
            return f"Module targets plugin API {api_version}, newer than this LatentFlow's {PLUGIN_API_VERSION}."
    requires = meta.get("requires_latentflow")
    if requires is not None:
        ok, reason = version_satisfies(_latentflow_version(), requires)
        if not ok:
            return f"Incompatible: {reason}."
    return None


def _maybe_install_requirements(mod_dir: Path) -> dict[str, Any] | None:
    """Optionally pip-install ``requirements.txt`` (off unless LATENTFLOW_AUTO_INSTALL_MODULES=true).

    Never raises. Returns ``None`` when nothing was attempted, else a summary dict that is
    stored on the module record so a failed or timed-out install is visible."""
    if not _env_flag("LATENTFLOW_AUTO_INSTALL_MODULES"):
        return None
    req_file = mod_dir / "requirements.txt"
    if not req_file.is_file():
        return None
    require_hashes = _env_flag("LATENTFLOW_MODULE_REQUIRE_HASHES")
    result: dict[str, Any] = {"attempted": True, "ok": False, "returncode": None, "require_hashes": require_hashes, "error": None}
    try:
        blocked = _blocked_requirement_options(req_file)
    except OSError as exc:
        result["error"] = f"could not read requirements.txt: {exc}"
        return result
    if blocked and not _env_flag("LATENTFLOW_MODULE_ALLOW_PIP_OPTIONS"):
        result["error"] = (
            "requirements.txt contains pip options that change where or what pip installs ("
            + ", ".join(blocked[:5])
            + "); not installed (an operator can allow this with LATENTFLOW_MODULE_ALLOW_PIP_OPTIONS=true)"
        )
        return result
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"]
    if require_hashes:
        cmd.append("--require-hashes")
    constraints = _write_core_constraints()
    if constraints is not None:
        cmd += ["-c", str(constraints)]
    cmd += ["-r", str(req_file)]
    logger.info("[custom_modules] Installing requirements for %s...", mod_dir.name)
    try:
        proc = subprocess.run(cmd, check=False, timeout=300, capture_output=True, text=True)
        result["returncode"] = proc.returncode
        result["ok"] = proc.returncode == 0
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-2000:]
            result["error"] = f"pip exited with code {proc.returncode}: {tail}" if tail else f"pip exited with code {proc.returncode}"
    except subprocess.TimeoutExpired:
        result["error"] = "pip install timed out after 300 s"
    except Exception as exc:  # OSError, missing pip, ...
        result["error"] = f"pip install failed to run: {exc}"
    finally:
        if constraints is not None:
            try:
                constraints.unlink()
            except OSError:
                pass
    return result


# Global pip options that change the package source or pull in other files. Per-requirement
# options such as --hash stay allowed.
_BLOCKED_PIP_OPTIONS = (
    "-i", "--index-url", "--extra-index-url", "--no-index", "-f", "--find-links", "--trusted-host",
    "-e", "--editable", "-r", "--requirement", "-c", "--constraint", "--pre", "--use-feature",
)


def _blocked_requirement_options(req_file: Path) -> list[str]:
    """Global pip options found in ``requirements.txt`` (line continuations joined)."""
    text = req_file.read_text(encoding="utf-8", errors="replace").replace("\\\n", " ")
    found: list[str] = []
    for raw in text.splitlines():
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        for token in line.split():
            opt = token.split("=", 1)[0]
            if opt in _BLOCKED_PIP_OPTIONS and opt not in found:
                found.append(opt)
        # A URL or path in place of a package name also bypasses the index.
        first = line.split()[0]
        if ("://" in first or first.startswith((".", "/"))) and first not in found:
            found.append(first[:80])
    return found


def _write_core_constraints() -> Path | None:
    """A pip constraints file pinning LatentFlow's own installed dependencies, so a module's
    requirements cannot upgrade, downgrade or replace packages core relies on. ``None`` when
    the installed metadata is unavailable (e.g. running from a source tree without install)."""
    import importlib.metadata as md
    import tempfile

    try:
        requires = md.requires("latentflow") or []
    except md.PackageNotFoundError:
        return None
    pins: list[str] = []
    for req in requires:
        marker = req.split(";", 1)[1] if ";" in req else ""
        if "extra" in marker:
            continue  # optional extras are not part of the base install
        m = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", req)
        if not m:
            continue
        try:
            pins.append(f"{m.group(1)}=={md.version(m.group(1))}")
        except md.PackageNotFoundError:
            continue
    if not pins:
        return None
    try:
        fd, name = tempfile.mkstemp(prefix="latentflow-core-constraints-", suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(pins) + "\n")
        return Path(name)
    except OSError:
        return None


# --------------------------------------------------------------------------- UI specs


def _normalize_module_url(raw: Any, folder: str, *, allow_external: bool) -> tuple[str, str | None]:
    """Normalise a panel/script URL so it points inside the module's own web/ directory.

    Returns ``(url, error)``. Relative paths (``panel.html``, ``./panel.html``) are prefixed with
    ``/api/custom-modules/web/<folder>/``; absolute paths must already be inside that prefix."""
    url = str(raw or "").strip()
    if not url:
        return "", None
    if len(url) > _URL_MAX_LEN or "\\" in url or any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        return "", "URL is too long or contains invalid characters"
    lower = url.lower()
    if lower.startswith(("http://", "https://")):
        if allow_external and " " not in url:
            return url, None
        return "", "external URLs are disabled (operator can set LATENTFLOW_ALLOW_EXTERNAL_PANELS=true for panel_url)"
    if url.startswith("//"):
        return "", "protocol-relative URLs are not allowed"
    if _SCHEME_RE.match(url):
        return "", f"URL scheme not allowed: {url.split(':', 1)[0]}"
    cut = min([i for i in (url.find("?"), url.find("#")) if i >= 0], default=len(url))
    path, suffix = url[:cut], url[cut:]
    prefix = f"{WEB_URL_PREFIX}{folder}/"
    if path.startswith("/"):
        if not path.startswith(prefix):
            return "", f"URL must point inside this module's own {prefix}"
        rel = path[len(prefix):]
    else:
        rel = path[2:] if path.startswith("./") else path
    decoded = urllib.parse.unquote(rel)
    parts = decoded.split("/")
    if not rel or any(p in ("", ".", "..") for p in parts) or "\\" in decoded:
        return "", "URL path must be a plain relative file path without '.' or '..' segments"
    return prefix + rel + suffix, None


def _sanitize_ui_spec(spec: UIExtensionSpec, folder: str) -> tuple[UIExtensionSpec | None, list[str]]:
    """Validate a UIExtensionSpec. Returns ``(clean_spec | None, warnings)``."""
    notes: list[str] = []
    ext_id = str(getattr(spec, "id", "") or "").strip()
    if not ext_id or len(ext_id) > _UI_ID_MAX_LEN or not _UI_ID_RE.match(ext_id):
        return None, [f"UI extension id {ext_id[:80]!r} rejected: must match {_UI_ID_RE.pattern} and be <= {_UI_ID_MAX_LEN} chars"]
    title = str(getattr(spec, "title", "") or "").strip()
    if not title:
        return None, [f"UI extension {ext_id!r} rejected: empty title"]
    slot = str(getattr(spec, "slot", "") or "topbar").strip()
    if slot not in UI_SLOTS:
        return None, [f"UI extension {ext_id!r} rejected: slot {slot[:40]!r} not in {sorted(UI_SLOTS)}"]
    accent = str(getattr(spec, "accent", "") or DEFAULT_ACCENT).strip()
    if not _HEX_RE.match(accent):
        notes.append(f"UI extension {ext_id!r}: accent {accent[:40]!r} is not #rgb/#rrggbb, using default")
        accent = DEFAULT_ACCENT
    max_width = str(getattr(spec, "max_width", "") or DEFAULT_MAX_WIDTH).strip()
    if not _CSS_LEN_RE.match(max_width):
        notes.append(f"UI extension {ext_id!r}: max_width {max_width[:40]!r} is not a simple CSS length, using default")
        max_width = DEFAULT_MAX_WIDTH
    icon = str(getattr(spec, "icon", "") or DEFAULT_ICON).strip()
    if not _ICON_RE.match(icon):
        notes.append(f"UI extension {ext_id!r}: icon {icon[:40]!r} is invalid, using default")
        icon = DEFAULT_ICON
    allow_external = _env_flag("LATENTFLOW_ALLOW_EXTERNAL_PANELS")
    panel_url, err = _normalize_module_url(getattr(spec, "panel_url", ""), folder, allow_external=allow_external)
    if err:
        return None, notes + [f"UI extension {ext_id!r} rejected: panel_url {err}"]
    script_url, err = _normalize_module_url(getattr(spec, "script_url", ""), folder, allow_external=False)
    if err:
        return None, notes + [f"UI extension {ext_id!r} rejected: script_url {err}"]
    raw_types = getattr(spec, "node_types", None)
    node_types = (
        [str(t)[:_NODE_TYPE_MAX_LEN] for t in list(raw_types)[:_NODE_TYPES_MAX] if isinstance(t, str) and t]
        if isinstance(raw_types, (list, tuple, set))
        else []
    )
    clean = UIExtensionSpec(
        id=ext_id,
        title=title[:_TITLE_MAX_LEN],
        subtitle=str(getattr(spec, "subtitle", "") or "")[:_SUBTITLE_MAX_LEN],
        icon=icon,
        accent=accent,
        slot=slot,
        panel_url=panel_url,
        script_url=script_url,
        node_types=node_types,
        max_width=max_width,
        module_folder=folder,
    )
    return clean, notes


def register_module_router(router: Any) -> Any:
    """Register a FastAPI ``APIRouter`` from inside a custom module's ``__init__.py``.

    Only ``fastapi.APIRouter`` instances are accepted; anything else is ignored with a warning
    on the module record. Route policy (``/api/`` prefix, reserved paths, collisions) is
    enforced when the module finishes loading and again when routers are mounted."""
    folder = _ACTIVE_LOADING_FOLDER or "custom"
    from fastapi import APIRouter

    if not isinstance(router, APIRouter):
        _warn(folder, f"register_module_router ignored a {type(router).__name__} (only fastapi.APIRouter is accepted)")
        return router
    if not any(existing is router for _, existing in _MODULE_ROUTERS):
        _MODULE_ROUTERS.append((folder, router))
    return router


def register_ui_extension(spec: UIExtensionSpec) -> UIExtensionSpec:
    """Register a declarative UI action/panel from inside a custom module's ``__init__.py``.

    The extension is owned by the module being loaded (a caller-supplied ``module_folder``
    that differs is ignored). A module may replace its own extension by id; claiming an id
    owned by a different module is rejected and recorded as a warning on the claimant."""
    folder = _ACTIVE_LOADING_FOLDER or str(getattr(spec, "module_folder", "") or "custom")
    if not isinstance(spec, UIExtensionSpec):
        _warn(folder, f"register_ui_extension ignored a {type(spec).__name__} (expected UIExtensionSpec)")
        return spec
    claimed = str(spec.module_folder or "")
    if _ACTIVE_LOADING_FOLDER and claimed and claimed != _ACTIVE_LOADING_FOLDER:
        _warn(folder, f"UI extension {spec.id!r}: ignoring module_folder={claimed!r}; extensions belong to the module that registers them")
    clean, notes = _sanitize_ui_spec(spec, folder)
    for note in notes:
        _warn(folder, note)
    if clean is None:
        return spec
    for existing in _UI_EXTENSIONS:
        if existing.id == clean.id and existing.module_folder != folder:
            _warn(folder, f"UI extension id {clean.id!r} is already owned by module {existing.module_folder!r}; rejected")
            return spec
    _UI_EXTENSIONS[:] = [e for e in _UI_EXTENSIONS if e.id != clean.id]
    _UI_EXTENSIONS.append(clean)
    if not spec.module_folder:
        spec.module_folder = folder  # historical behaviour: callers saw the folder filled in
    return clean


def _register_pyproject_ui_specs(folder: str, ui_cfg: Any) -> None:
    if isinstance(ui_cfg, dict):
        items: list[Any] = [ui_cfg]
    elif isinstance(ui_cfg, list):
        items = ui_cfg
    else:
        if ui_cfg:
            _warn(folder, "[tool.latentflow.ui] must be a table or an array of tables; ignored")
        return
    for item in items:
        if not isinstance(item, dict) or not item.get("id") or not item.get("title"):
            _warn(folder, "[tool.latentflow.ui] entry without id/title ignored")
            continue
        raw_types = item.get("node_types")
        register_ui_extension(
            UIExtensionSpec(
                id=str(item["id"]),
                title=str(item["title"]),
                subtitle=str(item.get("subtitle") or ""),
                icon=str(item.get("icon") or DEFAULT_ICON),
                accent=str(item.get("accent") or DEFAULT_ACCENT),
                slot=str(item.get("slot") or "topbar"),
                panel_url=str(item.get("panel") or item.get("panel_url") or ""),
                script_url=str(item.get("script") or item.get("script_url") or ""),
                node_types=[str(x) for x in raw_types] if isinstance(raw_types, list) else [],
                max_width=str(item.get("max_width") or DEFAULT_MAX_WIDTH),
                module_folder=folder,
            )
        )


# --------------------------------------------------------------------------- routes


def _flat_routes(routes: Any) -> list[Any]:
    """Every effective route in ``routes``, with included routers expanded.

    Older FastAPI copied routes into the parent on ``include_router``; newer FastAPI appends one
    lazy ``_IncludedRouter`` entry that has no ``path`` / ``methods`` of its own. Its public
    ``fastapi.routing.iter_route_contexts`` yields one context per effective route (prefix
    applied), with ``path``, ``methods`` and ``path_regex``. Without it the list is already flat."""
    items = list(routes or [])
    try:
        from fastapi.routing import iter_route_contexts
    except ImportError:
        return items
    try:
        return list(iter_route_contexts(items))
    except Exception as exc:  # pragma: no cover - defensive; entries without a path fail policy
        logger.warning("[custom_modules] Could not expand included routers: %s", exc)
        return items


def _original_route(route: Any) -> Any:
    return getattr(route, "original_route", None) or route


def _route_path(route: Any) -> str | None:
    path = getattr(route, "path", None)
    return path if isinstance(path, str) else None


def _route_regex(route: Any) -> Any:
    regex = getattr(route, "path_regex", None)
    if regex is not None:
        return regex
    path = _route_path(route)
    if not path:
        return None
    try:
        from starlette.routing import compile_path

        return compile_path(path)[0]
    except Exception:  # pragma: no cover - defensive
        return None


def _route_methods(route: Any) -> list[str]:
    from starlette.routing import Mount, WebSocketRoute

    original = _original_route(route)
    if isinstance(original, WebSocketRoute):
        return ["WEBSOCKET"]
    if isinstance(original, Mount):
        return ["MOUNT"]
    methods = getattr(route, "methods", None) or getattr(original, "methods", None) or ()
    return sorted(str(m).upper() for m in methods) or ["ANY"]


def route_keys(route: Any) -> list[tuple[str, str]]:
    path = _route_path(route) or ""
    return [(m, path) for m in _route_methods(route)]


def _methods_overlap(a: list[str], b: list[str]) -> bool:
    sa, sb = set(a), set(b)
    if "WEBSOCKET" in sa or "WEBSOCKET" in sb:
        return "WEBSOCKET" in sa and "WEBSOCKET" in sb
    return bool(sa & sb) or bool({"ANY", "MOUNT"} & (sa | sb))


def _is_reserved_path(path: str) -> bool:
    return path in RESERVED_EXACT_PATHS or path.startswith(RESERVED_PREFIXES)


def _matches_public_path(route: Any, path: str) -> str | None:
    """The auth-exempt path this route would answer, if any (exact or via a path pattern)."""
    if path in PUBLIC_API_PATHS:
        return path
    regex = _route_regex(route)
    if regex is None:
        return None
    for public in sorted(PUBLIC_API_PATHS):
        if regex.match(public):
            return public
    return None


def check_router_policy(router: Any) -> tuple[list[str], list[str]]:
    """Validate a module router. Returns ``(errors, warnings)``.

    Errors (router rejected, module marked ``error``): not an APIRouter, a route outside
    ``/api/`` (the auth middleware only guards ``/api/*``), a reserved core path, or a route that
    would answer one of the auth-exempt ``PUBLIC_API_PATHS`` (with any method), since the
    middleware skips authentication for those paths whatever the method.
    Warnings: routes outside ``/api/custom-modules/`` (allowed for compatibility) and
    websocket routes (the HTTP auth middleware does not cover them)."""
    from fastapi import APIRouter

    if not isinstance(router, APIRouter):
        return [f"{type(router).__name__} is not a fastapi.APIRouter"], []
    errors: list[str] = []
    notes: list[str] = []
    for route in _flat_routes(router.routes):
        path = _route_path(route)
        if path is None or not path.startswith("/api/"):
            errors.append(f"route {path!r} is outside /api/ (only /api/* is covered by authentication)")
            continue
        if _is_reserved_path(path):
            errors.append(f"route {path!r} uses a path reserved for LatentFlow core")
            continue
        public = _matches_public_path(route, path)
        if public:
            errors.append(f"route {path!r} would answer {public!r}, which is exempt from authentication")
            continue
        if not path.startswith(MODULE_API_PREFIX):
            notes.append(f"route {path!r} is outside /api/custom-modules/ (allowed for compatibility; prefer /api/custom-modules/<name>/)")
        if "WEBSOCKET" in _route_methods(route):
            notes.append(f"websocket route {path!r} is not covered by the HTTP auth middleware; the module must authenticate it")
    return errors, notes


def _validate_folder_routers(folder: str) -> None:
    """Load-time policy check for every router a folder registered; raises ModulePolicyError."""
    errors: list[str] = []
    for owner, router in list(_MODULE_ROUTERS):
        if owner != folder:
            continue
        errs, notes = check_router_policy(router)
        errors.extend(errs)
        for note in notes:
            _warn(folder, note)
    if errors:
        raise ModulePolicyError("Router rejected: " + "; ".join(errors))


def _collect_routers_from_module(module: Any, folder: str) -> None:
    from fastapi import APIRouter

    mod_router = getattr(module, "router", None)
    if mod_router is not None:
        if isinstance(mod_router, APIRouter):
            register_module_router(mod_router)
        else:
            _warn(folder, f"module attribute 'router' is a {type(mod_router).__name__}, not an APIRouter; ignored")
    extra = getattr(module, "routers", None)
    if extra is None:
        return
    if isinstance(extra, dict):
        candidates = list(extra.values())
    elif isinstance(extra, (list, tuple, set, frozenset)):
        candidates = list(extra)
    elif isinstance(extra, APIRouter):
        candidates = [extra]
    else:
        _warn(folder, f"module attribute 'routers' is a {type(extra).__name__}; expected a list of APIRouter; ignored")
        return
    for r in candidates:
        if isinstance(r, APIRouter):
            register_module_router(r)
        else:
            _warn(folder, f"module attribute 'routers' contains a {type(r).__name__}; ignored")


def _core_override_mode(folder: str) -> str | None:
    """How a router of ``folder`` that collides with core routes is treated.

    ``"operator"``: listed in LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES. ``"legacy"``: the module
    declares no ``[tool.latentflow] api_version``, i.e. it was written before plugin API 1.0, when
    module routers were mounted in front of core; it keeps that behaviour (deprecated, removed in
    plugin API 2.0) unless LATENTFLOW_MODULE_STRICT_ROUTES=true. ``None``: the router is refused."""
    if folder in set(_env_list("LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES")):
        return "operator"
    if _env_flag("LATENTFLOW_MODULE_STRICT_ROUTES"):
        return None
    rec = _record_for(folder)
    if rec is not None and rec.get("api_version") is None:
        return "legacy"
    return None


def _snapshot_router(source: Any, entries: list[Any], *, carry_lifecycle: bool) -> Any:
    """A fresh APIRouter holding ``entries`` (already validated). Mounting the snapshot instead
    of the module's own router means routes the module adds to its router after mounting are
    not served unchecked (newer FastAPI resolves included routers lazily). Sub-routers the module
    included into its router are kept as they are."""
    from fastapi import APIRouter

    snap = APIRouter()
    snap.routes.extend(entries)
    for attr in ("form_limits", "max_body_size", "default_response_class"):
        if hasattr(source, attr) and hasattr(snap, attr):
            try:
                setattr(snap, attr, getattr(source, attr))
            except Exception:  # pragma: no cover - defensive
                pass
    if carry_lifecycle:
        for attr in ("on_startup", "on_shutdown"):
            handlers = getattr(source, attr, None)
            if isinstance(handlers, list):
                setattr(snap, attr, list(handlers))
        if hasattr(source, "lifespan_context"):
            snap.lifespan_context = source.lifespan_context
    _mark_routes_changed(snap)
    return snap


def _mark_routes_changed(router: Any) -> None:
    mark = getattr(router, "_mark_routes_changed", None)
    if callable(mark):
        mark()


def _find_route_captures(candidates: list[tuple[int, str, list[Any]]]) -> dict[int, list[str]]:
    """Routers whose path pattern would capture a route of a *different* module mounted later.

    ``candidates`` holds ``(index, folder, flat_routes)`` in mount order. Earlier routes win in
    routing, so a pattern such as ``/api/custom-modules/{name}/state`` or ``/api/{rest:path}``
    from an earlier module would silently answer a later module's literal route."""
    out: dict[int, list[str]] = {}
    for pos, (idx, folder, routes) in enumerate(candidates):
        for route in routes:
            path = _route_path(route) or ""
            regex = _route_regex(route)
            if regex is None or ("{" not in path and "MOUNT" not in _route_methods(route)):
                continue  # a literal route only matches its own path (exact collisions are handled separately)
            methods = _route_methods(route)
            for _later_idx, other, other_routes in candidates[pos + 1:]:
                if other == folder:
                    continue
                for victim in other_routes:
                    vpath = _route_path(victim) or ""
                    if not vpath or vpath == path or not _methods_overlap(methods, _route_methods(victim)):
                        continue
                    if regex.match(vpath):
                        out.setdefault(idx, []).append(f"{path} would capture {vpath} of module {other!r}")
    return out


def mount_custom_module_routers(app: Any) -> list[dict[str, Any]]:
    """Mount every loaded module's routers on ``app``. Call AFTER all core routes exist.

    * Module routes are appended after core routes, so core wins routing.
    * A router with a ``(method, path)`` that collides with another module's route, or whose
      path pattern would capture a route of a module mounted after it, is rejected and a warning
      is recorded (the module stays loaded).
    * A router that collides with a core ``(method, path)`` is rejected, unless the operator
      lists the folder in LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES or the module predates plugin
      API 1.0 (no ``api_version``; see ``_core_override_mode``). Then only the colliding routes
      are placed in front of core routes, with a warning; the rest are appended as usual.
    * A router that fails policy or whose ``include_router`` raises marks the module ``error``
      and rolls back everything the module registered (including routes already mounted).

    Keys and route lists come from the module's own routers (flattened), never from the shape
    of ``app.router.routes``, which differs between FastAPI versions. Returns the module records."""
    core_flat = [r for r in _flat_routes(app.router.routes) if _route_path(r)]
    core_keys: set[tuple[str, str]] = {k for r in core_flat for k in route_keys(r)}
    claimed: dict[tuple[str, str], str] = {}
    mounted: dict[str, list[Any]] = {}

    for rec in _LOADED_MODULES:
        rec["routes"] = []

    routers = list(_MODULE_ROUTERS)
    candidates: list[tuple[int, str, list[Any]]] = []
    for idx, (folder, router) in enumerate(routers):
        rec = _record_for(folder)
        if rec is not None and rec.get("status") == STATUS_LOADED:
            try:
                candidates.append((idx, folder, _flat_routes(router.routes)))
            except Exception:  # pragma: no cover - a broken router fails below with a proper error
                continue
    captures = _find_route_captures(candidates)

    for idx, (folder, router) in enumerate(routers):
        rec = _record_for(folder)
        if rec is None or rec.get("status") != STATUS_LOADED:
            if rec is None:
                logger.warning("[custom_modules] Router registered outside a module load (%s) not mounted.", folder)
            continue
        before = {id(r) for r in app.router.routes}
        try:
            errors, _notes = check_router_policy(router)
            if errors:
                raise ModulePolicyError("Router rejected: " + "; ".join(errors))
            entries = list(router.routes)
            flat = _flat_routes(entries)
            keys = [k for route in flat for k in route_keys(route)]
            if idx in captures:
                _warn(folder, "router rejected: its path pattern would capture another module's route: " + "; ".join(captures[idx]))
                continue
            module_hits = sorted({(k, claimed[k]) for k in keys if k in claimed and claimed[k] != folder})
            if module_hits:
                desc = ", ".join(f"{m} {p} (owned by {owner})" for (m, p), owner in module_hits)
                _warn(folder, f"router rejected: route collision with another module: {desc}")
                continue
            core_hits = sorted({k for k in keys if k in core_keys})
            mode = _core_override_mode(folder) if core_hits else None
            if core_hits and mode is None:
                desc = ", ".join(f"{m} {p}" for m, p in core_hits)
                _warn(
                    folder,
                    f"router rejected: it would shadow core route(s) {desc} "
                    "(an operator can allow this with LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES)",
                )
                continue
            front: list[Any] = []
            if mode:
                front = [e for e in entries if any(k in core_keys for r in _flat_routes([e]) for k in route_keys(r))]
            rest = [e for e in entries if not any(e is f for f in front)]
            added: list[Any] = []
            try:
                if front:
                    start = len(app.router.routes)
                    app.include_router(_snapshot_router(router, front, carry_lifecycle=False))
                    front_new = list(app.router.routes[start:])
                    del app.router.routes[start:]
                    app.router.routes[0:0] = front_new
                    added.extend(front_new)
                start = len(app.router.routes)
                app.include_router(_snapshot_router(router, rest, carry_lifecycle=True))
                added.extend(app.router.routes[start:])
            except BaseException:
                app.router.routes[:] = [r for r in app.router.routes if id(r) in before]
                raise
            finally:
                _mark_routes_changed(app.router)
            if mode:
                desc = ", ".join(f"{m} {p}" for m, p in core_hits)
                if mode == "operator":
                    _warn(folder, f"overrides core route(s) {desc} (operator-approved via LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES)")
                else:
                    _warn(
                        folder,
                        f"overrides core route(s) {desc} (deprecated legacy behaviour for modules without "
                        "[tool.latentflow] api_version; move these routes under /api/custom-modules/<name>/, "
                        "or an operator can refuse it with LATENTFLOW_MODULE_STRICT_ROUTES=true)",
                    )
            _warn_shadowed(folder, [r for r in flat if not any(k in core_keys for k in route_keys(r))], core_flat)
            mounted.setdefault(folder, []).extend(added)
            for k in keys:
                claimed.setdefault(k, folder)
            rec["routes"].extend(f"{m} {p}" for m, p in keys)
        except (Exception, SystemExit) as exc:
            removed = {id(r) for r in mounted.pop(folder, [])}
            if removed:
                app.router.routes[:] = [r for r in app.router.routes if id(r) not in removed]
                _mark_routes_changed(app.router)
            for k in [k for k, owner in claimed.items() if owner == folder]:
                claimed.pop(k, None)
            rec["status"] = STATUS_ERROR
            rec["error"] = f"Failed mounting routes: {exc}"
            rec["routes"] = []
            logger.warning("[custom_modules] %s: %s", folder, rec["error"])
            _rollback_folder(folder)
            _refresh_record(rec)
        finally:
            rec["warnings"] = list(_MODULE_WARNINGS.get(folder, []))
    return list(_LOADED_MODULES)


def _warn_shadowed(folder: str, new_routes: list[Any], core_routes: list[Any]) -> None:
    """Warn when a core route pattern (e.g. ``/api/runs/{run_id}``) matches a module path."""
    for r in new_routes:
        path = _route_path(r) or ""
        if not path:
            continue
        mod_methods = _route_methods(r)
        for c in core_routes:
            regex = _route_regex(c)
            if regex is None or _route_path(c) == path:
                continue
            if _methods_overlap(mod_methods, _route_methods(c)) and regex.match(path):
                _warn(folder, f"route {path!r} may be unreachable: core route {_route_path(c)!r} matches it first")
                break

# --------------------------------------------------------------------------- data collection


def _is_core_node_type(node_type: str) -> bool:
    """True when ``node_type`` is registered by LatentFlow itself (not by a custom module)."""
    try:
        from latentflow.core.registry import NodeRegistry

        cls = NodeRegistry.get(node_type)
    except Exception:  # pragma: no cover - registry import never fails in practice
        return False
    return cls is not None and str(getattr(cls, "__module__", "")).startswith("latentflow.")


def _clean_locale_section(section: str, entries: dict[str, Any], folder: str, lang: str) -> dict[str, Any]:
    """Keep only well-typed locale entries. The Studio renders these strings directly, so a
    non-string value would crash it. Core node titles in a language core ships cannot be
    relabelled by a module. Port and parameter labels are shared by core and modules and are
    not owner-checked (a module can change how a shared label reads, never crash the Studio)."""
    out: dict[str, Any] = {}
    dropped = 0
    for key, value in list(entries.items())[:_LOCALE_MAX_ENTRIES]:
        if not isinstance(key, str) or not key or len(key) > _LOCALE_KEY_MAX_LEN:
            dropped += 1
            continue
        if section == "nodes":
            if not isinstance(value, dict):
                dropped += 1
                continue
            if lang in _CORE_LOCALES and _is_core_node_type(key):
                _warn(folder, f"locale {lang}.nodes.{key[:80]} ignored: modules cannot relabel core nodes in a language core ships")
                continue
            fields = {
                k: v[:_LOCALE_VALUE_MAX_LEN]
                for k, v in value.items()
                if isinstance(k, str) and k in _LOCALE_NODE_FIELDS and isinstance(v, str)
            }
            if len(fields) != len(value):
                dropped += 1
            if fields:
                out[key] = fields
        elif isinstance(value, str):
            out[key] = value[:_LOCALE_VALUE_MAX_LEN]
        else:
            dropped += 1
    if len(entries) > _LOCALE_MAX_ENTRIES:
        dropped += len(entries) - _LOCALE_MAX_ENTRIES
    if dropped:
        _warn(folder, f"locale {lang}.{section}: {dropped} malformed entr{'y' if dropped == 1 else 'ies'} ignored (values must be strings)")
    return out


def _stage_locales(mod_dir: Path, folder: str) -> int:
    loc_dir = _safe_subdir(mod_dir, "locales")
    if loc_dir is None:
        return 0
    staged: dict[str, dict[str, Any]] = {}
    count = 0
    for lf in _safe_files(loc_dir, "*.json"):
        lang = lf.stem.lower()
        try:
            if not _LOCALE_LANG_RE.match(lang):
                _warn(folder, f"locale file {lf.name!r} ignored: name must be a language code such as pt.json")
                continue
            payload = json.loads(lf.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                continue
            bucket = staged.setdefault(lang, {"nodes": {}, "ports": {}, "params": {}})
            for section in ("nodes", "ports", "params"):
                if isinstance(payload.get(section), dict):
                    bucket[section].update(_clean_locale_section(section, payload[section], folder, lang))
            count += 1
        except Exception as exc:
            _warn(folder, f"failed reading locale {lf.name}: {exc}")
    _MODULE_LOCALES[folder] = staged
    return count


def _template_problem(tpl: Any) -> str | None:
    """Why a module template cannot be listed, or ``None``. ``GET /api/templates`` annotates
    every template, so one malformed template must never reach it."""
    if not isinstance(tpl, dict):
        return "not a JSON object"
    nodes = tpl.get("nodes")
    if not isinstance(nodes, list):
        return "'nodes' must be a list"
    for i, node in enumerate(nodes):
        if not isinstance(node, dict):
            return f"nodes[{i}] is not an object"
        if not isinstance(node.get("id"), str) or not node["id"]:
            return f"nodes[{i}] needs a string 'id'"
        if not isinstance(node.get("type"), str) or not node["type"]:
            return f"nodes[{i}] needs a string 'type'"
        if "params" in node and not isinstance(node["params"], dict):
            return f"nodes[{i}].params must be an object"
    edges = tpl.get("edges")
    if edges is not None and not (isinstance(edges, list) and all(isinstance(e, dict) for e in edges)):
        return "'edges' must be a list of objects"
    for key in ("id", "name", "description", "badge"):
        if key in tpl and not isinstance(tpl[key], str):
            return f"'{key}' must be a string"
    return None


def _stage_templates(mod_dir: Path, folder: str, mod_name: str) -> int:
    tpl_dir = _safe_subdir(mod_dir, "templates")
    if tpl_dir is None:
        return 0
    staged: list[dict[str, Any]] = []
    for tf in _safe_files(tpl_dir, "*.json"):
        try:
            tpl = json.loads(tf.read_text(encoding="utf-8"))
            problem = _template_problem(tpl)
            if problem:
                _warn(folder, f"template {tf.name} ignored: {problem}")
                continue
            tpl.setdefault("badge", f"Plugin · {mod_name}")
            tpl["_source_module"] = mod_name
            staged.append(tpl)
        except Exception as exc:
            _warn(folder, f"failed loading template {tf.name}: {exc}")
    _MODULE_TEMPLATES[folder] = staged
    return len(staged)


def _stage_assets(mod_dir: Path, folder: str) -> list[str]:
    asset_dir = _safe_subdir(mod_dir, "assets")
    if asset_dir is None:
        return []
    staged: dict[str, Path] = {}
    try:
        entries = sorted(asset_dir.iterdir())
    except OSError:
        return []
    for af in entries:
        try:
            if af.suffix.lower() not in _ASSET_EXTS:
                continue
            resolved = af.resolve()
            if not resolved.is_file() or not _is_inside(resolved, asset_dir):
                if af.is_symlink():
                    _warn(folder, f"asset {af.name!r} is a symlink leaving assets/; ignored")
                continue
            staged.setdefault(af.stem, resolved)
        except OSError:
            continue
    _MODULE_ASSETS[folder] = staged
    return list(staged)


def _collect_web_dir(mod_dir: Path, folder: str) -> str:
    web_dir = _safe_subdir(mod_dir, "web")
    if web_dir is None:
        if (mod_dir / "web").is_symlink():
            _warn(folder, "web/ is a symlink leaving the module; ignored")
        return ""
    _WEB_DIRS[folder] = web_dir
    entry_js = web_dir / "index.js"
    try:
        if entry_js.is_file() and _is_inside(entry_js.resolve(), web_dir):
            return f"{WEB_URL_PREFIX}{folder}/index.js"
    except OSError:
        pass
    return ""


def _loaded_folders_in_order() -> list[str]:
    return [r["folder"] for r in _LOADED_MODULES if r.get("status") == STATUS_LOADED]


def _rebuild_aggregates() -> None:
    """Rebuild templates / locales / assets from per-module staging, first module wins."""
    order = _loaded_folders_in_order()
    _CUSTOM_TEMPLATES[:] = [t for f in order for t in _MODULE_TEMPLATES.get(f, [])]
    _CUSTOM_ASSETS.clear()
    for f in order:
        for stem, path in _MODULE_ASSETS.get(f, {}).items():
            if stem in _CUSTOM_ASSETS:
                _warn(f, f"asset {stem!r} is already provided by another module; ignored")
                continue
            _CUSTOM_ASSETS[stem] = path
    _CUSTOM_LOCALES.clear()
    owners: dict[tuple[str, str, str], str] = {}
    for f in order:
        for lang, sections in _MODULE_LOCALES.get(f, {}).items():
            bucket = _CUSTOM_LOCALES.setdefault(lang, {"nodes": {}, "ports": {}, "params": {}})
            for section, entries in sections.items():
                for key, value in entries.items():
                    owner = owners.get((lang, section, key))
                    if owner is not None and owner != f:
                        _warn(f, f"locale key {lang}.{section}.{key} is already provided by module {owner!r}; ignored")
                        continue
                    owners[(lang, section, key)] = f
                    bucket[section][key] = value


def _rollback_folder(folder: str) -> None:
    """Remove everything ``folder`` registered (routers, UI, web dir, assets, templates,
    locales, sys.modules entries). Nodes / executors a module registered are left alone."""
    _MODULE_ROUTERS[:] = [(f, r) for f, r in _MODULE_ROUTERS if f != folder]
    _UI_EXTENSIONS[:] = [e for e in _UI_EXTENSIONS if e.module_folder != folder]
    _WEB_DIRS.pop(folder, None)
    _MODULE_TEMPLATES.pop(folder, None)
    _MODULE_LOCALES.pop(folder, None)
    _MODULE_ASSETS.pop(folder, None)
    key = _MODULE_KEYS.get(folder)
    if key:
        _purge_sys_modules(key)
    _rebuild_aggregates()


def _refresh_record(rec: dict[str, Any]) -> None:
    folder = rec["folder"]
    loaded = rec.get("status") == STATUS_LOADED
    rec["ui_extensions"] = [asdict(e) for e in _UI_EXTENSIONS if e.module_folder == folder] if loaded else []
    assets = list(_MODULE_ASSETS.get(folder, {})) if loaded else []
    rec["asset_types"] = [a for a in assets if _CUSTOM_ASSETS.get(a) == _MODULE_ASSETS[folder][a]] if loaded else []
    rec["assets_loaded"] = len(rec["asset_types"])
    if not loaded:
        rec["templates_loaded"] = 0
        rec["locales_loaded"] = 0
        rec["web_entry"] = ""
    rec["warnings"] = list(_MODULE_WARNINGS.get(folder, []))


# --------------------------------------------------------------------------- discovery


def _new_record(entry: Path, meta: dict[str, Any], mod_name: str) -> dict[str, Any]:
    return {
        "folder": entry.name,
        "name": mod_name,
        "version": str(meta.get("version") or "0.1.0"),
        "description": str(meta.get("description") or ""),
        "path": str(entry),
        "has_requirements": (entry / "requirements.txt").exists(),
        "has_pyproject": (entry / "pyproject.toml").exists(),
        "status": STATUS_LOADED,
        "error": None,
        "templates_loaded": 0,
        "locales_loaded": 0,
        "assets_loaded": 0,
        "asset_types": [],
        "web_entry": "",
        "ui_extensions": [],
        # --- additive keys (plugin API 1.0) ---
        "warnings": [],
        "api_version": meta.get("api_version"),
        "requires_latentflow": meta.get("requires_latentflow"),
        "declared_dependencies": {
            "pyproject": list(meta.get("dependencies") or []),
            "requirements_txt": _read_requirements_lines(entry),
        },
        "install": None,
        "routes": [],
        "has_python_entry": (entry / "__init__.py").is_file(),
        "disabled_reason": None,
    }


def _disabled_reason(folder: str) -> str | None:
    if _env_flag("LATENTFLOW_DISABLE_CUSTOM_MODULES"):
        return "All custom modules are disabled (LATENTFLOW_DISABLE_CUSTOM_MODULES=true)."
    if folder in set(_env_list("LATENTFLOW_DISABLED_MODULES")):
        return "Disabled by operator (LATENTFLOW_DISABLED_MODULES)."
    allow = _env_list("LATENTFLOW_MODULE_ALLOWLIST")
    if allow and folder not in set(allow):
        return "Not in LATENTFLOW_MODULE_ALLOWLIST."
    return None


def _import_module(entry: Path, mod_key: str) -> Any:
    init_py = entry / "__init__.py"
    _purge_sys_modules(mod_key)  # clean import on force_reload; no stale submodules
    spec = importlib.util.spec_from_file_location(
        mod_key,
        str(init_py),
        submodule_search_locations=[str(entry)],
    )
    if not spec or not spec.loader:
        raise ImportError(f"Cannot create an import spec for {init_py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_key] = module
    spec.loader.exec_module(module)
    return module


def _load_one(entry: Path, record: dict[str, Any], meta: dict[str, Any], mod_name: str) -> None:
    """All per-module work. Any exception propagates to the caller, which rolls back."""
    folder = entry.name
    _register_pyproject_ui_specs(folder, meta.get("ui"))
    if (entry / "__init__.py").is_file():
        install = _maybe_install_requirements(entry)
        record["install"] = install
        if install and install.get("error"):
            _warn(folder, f"dependency install failed: {install['error']}")
        module = _import_module(entry, _MODULE_KEYS[folder])
        _collect_routers_from_module(module, folder)
        mod_ui = getattr(module, "UI_EXTENSIONS", None)
        if isinstance(mod_ui, (list, tuple)):
            for ui_item in mod_ui:
                if isinstance(ui_item, UIExtensionSpec):
                    register_ui_extension(ui_item)
        elif mod_ui is not None:
            _warn(folder, "UI_EXTENSIONS must be a list of UIExtensionSpec; ignored")
    _validate_folder_routers(folder)
    record["templates_loaded"] = _stage_templates(entry, folder, mod_name)
    record["locales_loaded"] = _stage_locales(entry, folder)
    _stage_assets(entry, folder)
    record["web_entry"] = _collect_web_dir(entry, folder)


def _reset_state() -> None:
    for key in _MODULE_KEYS.values():
        _purge_sys_modules(key)
    _LOADED_MODULES.clear()
    _CUSTOM_TEMPLATES.clear()
    _CUSTOM_LOCALES.clear()
    _CUSTOM_ASSETS.clear()
    _MODULE_ROUTERS.clear()
    _UI_EXTENSIONS.clear()
    _WEB_DIRS.clear()
    _MODULE_TEMPLATES.clear()
    _MODULE_LOCALES.clear()
    _MODULE_ASSETS.clear()
    _MODULE_KEYS.clear()
    _MODULE_WARNINGS.clear()


def discover_and_load_custom_modules(force_reload: bool = False) -> list[dict[str, Any]]:
    """Auto-discovers and loads all ComfyUI-style custom modules from custom_modules/ and workspace/custom_modules/.
    Folders starting with '_' or '.' are skipped (used for _example_module reference templates).

    Never raises because of a module: each module is isolated and a failure only sets its
    record's ``status`` (``error`` / ``missing_dependency`` / ``incompatible``) and rolls back
    whatever it had registered. ``force_reload=True`` starts from a clean registry state.
    """
    global _INITIALIZED, _ACTIVE_LOADING_FOLDER
    if _INITIALIZED and not force_reload:
        return list(_LOADED_MODULES)

    _reset_state()

    seen_names: set[str] = set()
    used_keys: dict[str, str] = {}
    try:
        roots = get_custom_module_roots()
    except Exception as exc:
        logger.warning("[custom_modules] Could not list module roots: %s", exc)
        roots = []
    for root in roots:
        try:
            entries = sorted(root.iterdir())
        except OSError as exc:
            logger.warning("[custom_modules] Could not list %s: %s", root, exc)
            continue
        for entry in entries:
            try:
                if not entry.is_dir() or entry.name.startswith(("_", ".")):
                    continue
            except OSError:
                continue
            if entry.name in seen_names:
                logger.info("[custom_modules] %s in %s shadowed by an earlier root; skipped", entry.name, root)
                continue
            seen_names.add(entry.name)
            _load_entry(entry, used_keys)
            _ACTIVE_LOADING_FOLDER = ""

    _rebuild_aggregates()
    for rec in _LOADED_MODULES:
        _refresh_record(rec)
    _INITIALIZED = True
    return list(_LOADED_MODULES)


def _load_entry(entry: Path, used_keys: dict[str, str]) -> None:
    global _ACTIVE_LOADING_FOLDER
    folder = entry.name
    try:
        meta = _read_pyproject_meta(entry)
        mod_name = str(meta.get("name") or folder)
        record = _new_record(entry, meta, mod_name)
    except Exception as exc:  # pragma: no cover - defensive, metadata reading is guarded
        meta, mod_name = {}, folder
        record = {k: None for k in RECORD_KEYS}
        record.update({"folder": folder, "name": folder, "path": str(entry), "status": STATUS_ERROR,
                       "error": f"Could not read module metadata: {exc}", "warnings": [], "routes": [],
                       "asset_types": [], "ui_extensions": [], "web_entry": ""})
        _LOADED_MODULES.append(record)
        return
    _LOADED_MODULES.append(record)
    if meta.get("_parse_error"):
        _warn(folder, meta["_parse_error"])

    if len(folder) > _FOLDER_MAX_LEN or not _FOLDER_RE.match(folder):
        record["status"] = STATUS_ERROR
        record["error"] = f"Invalid module folder name {folder!r}: must match {_FOLDER_RE.pattern} (max {_FOLDER_MAX_LEN} chars)."
        return
    reason = _disabled_reason(folder)
    if reason:
        record["status"] = STATUS_DISABLED
        record["disabled_reason"] = reason
        return
    incompatible = check_compatibility(meta)
    if incompatible:
        record["status"] = STATUS_INCOMPATIBLE
        record["error"] = incompatible
        logger.warning("[custom_modules] %s: %s", folder, incompatible)
        return
    mod_key = module_key_for(folder)
    if mod_key in used_keys:
        record["status"] = STATUS_ERROR
        record["error"] = f"Module folder {folder!r} maps to the same import name as {used_keys[mod_key]!r}; rename one of them."
        return
    used_keys[mod_key] = folder
    _MODULE_KEYS[folder] = mod_key

    _ACTIVE_LOADING_FOLDER = folder
    try:
        _load_one(entry, record, meta, mod_name)
    except ModuleNotFoundError as exc:
        has_reqs = record.get("has_requirements")
        record["status"] = STATUS_MISSING_DEPENDENCY
        hint = f" Run: pip install -r {entry / 'requirements.txt'}" if has_reqs else ""
        record["error"] = f"Missing dependency '{exc.name}'.{hint}"
        logger.warning("[custom_modules] %s: %s", folder, record["error"])
        _rollback_folder(folder)
    except (Exception, SystemExit) as exc:
        record["status"] = STATUS_ERROR
        record["error"] = str(exc) or type(exc).__name__
        logger.warning("[custom_modules] Failed loading '%s': %s", folder, record["error"])
        _rollback_folder(folder)
    finally:
        _ACTIVE_LOADING_FOLDER = ""


# --------------------------------------------------------------------------- accessors


def get_custom_module_roots() -> list[Path]:
    """Returns the two supported ComfyUI-style custom_modules roots:
    1) <repo_root>/custom_modules  (local git clones)
    2) <repo_root>/workspace/custom_modules  (persistent volume in Docker / RunPod / Vast.ai)
    """
    repo_root = Path(__file__).resolve().parents[3]
    roots = [
        repo_root / "custom_modules",
        repo_root / "workspace" / "custom_modules",
    ]
    return [r for r in roots if r.exists() and r.is_dir()]


def get_loaded_custom_modules() -> list[dict[str, Any]]:
    return list(_LOADED_MODULES)


def get_custom_module_templates() -> list[dict[str, Any]]:
    return list(_CUSTOM_TEMPLATES)


def get_custom_module_locales() -> dict[str, dict[str, Any]]:
    return _CUSTOM_LOCALES


def get_custom_module_asset(node_type: str) -> Path | None:
    return _CUSTOM_ASSETS.get(node_type)


def get_custom_module_routers() -> list[tuple[str, Any]]:
    return list(_MODULE_ROUTERS)


def get_custom_module_ui_extensions() -> list[dict[str, Any]]:
    loaded = set(_loaded_folders_in_order())
    return [asdict(ext) for ext in _UI_EXTENSIONS if ext.module_folder in loaded or ext.module_folder == "custom"]


def get_custom_modules_payload() -> dict[str, Any]:
    """Body of ``GET /api/custom-modules`` (keys listed in PAYLOAD_KEYS, additive only)."""
    mods = get_loaded_custom_modules()
    asset_types = [t for m in mods if m.get("status") == STATUS_LOADED for t in (m.get("asset_types") or [])]
    return {
        "modules": mods,
        "ui_extensions": get_custom_module_ui_extensions(),
        "asset_types": asset_types,
        "api_version": PLUGIN_API_VERSION,
    }


def resolve_custom_module_web_file(module_folder: str, rel_path: str) -> Path | None:
    """Safely resolve a static file inside ``custom_modules/<module_folder>/web/``.

    Only modules that loaded successfully have a registered web dir; the resolved file must
    stay inside it (symlinks pointing outside are refused)."""
    web_root = _WEB_DIRS.get(module_folder)
    if web_root is None or not web_root.is_dir():
        return None
    rec = _record_for(module_folder)
    if rec is not None and rec.get("status") != STATUS_LOADED:
        return None
    clean = (rel_path or "").strip().lstrip("/")
    if not clean or "\\" in clean:
        return None
    parts = PurePosixPath(clean).parts
    if any(p in ("..", ".", "") for p in parts):
        return None
    try:
        candidate = web_root.joinpath(*parts).resolve()
    except OSError:
        return None
    if not candidate.is_file() or not candidate.is_relative_to(web_root):
        return None
    return candidate


def custom_module_static_headers(target: Path, kind: str) -> dict[str, str]:
    """Response headers for module static files. ``kind`` is ``"asset"`` or ``"web"``."""
    headers = {"X-Content-Type-Options": "nosniff", "Cache-Control": "no-cache, must-revalidate"}
    suffix = target.suffix.lower()
    if kind == "web" and suffix in _HTML_EXTS:
        headers["Content-Security-Policy"] = WEB_HTML_CSP
    elif kind == "asset" or suffix not in _NO_CSP_WEB_EXTS:
        headers["Content-Security-Policy"] = ASSET_CSP
    return headers


def custom_module_media_type(target: Path) -> str | None:
    suffix = target.suffix.lower()
    if suffix in _SCRIPT_EXTS:
        return "text/javascript"
    if suffix == ".svg":
        return "image/svg+xml"
    if suffix in _HTML_EXTS:
        return "text/html"
    return None


def create_custom_modules_router() -> Any:
    """Core ``/api/custom-modules*`` endpoints (listing, locales, assets, web files).

    ``main.py`` includes this router; tests mount the same router so they exercise the real
    handlers."""
    from fastapi import APIRouter, HTTPException
    from fastapi.responses import FileResponse

    core = APIRouter(tags=["custom-modules"])

    @core.get("/api/custom-modules")
    def list_custom_modules() -> dict:
        return get_custom_modules_payload()

    @core.get("/api/custom-modules/locales")
    def list_custom_module_locales() -> dict:
        return get_custom_module_locales()

    @core.get("/api/custom-modules/asset/{node_type}")
    def get_custom_module_node_asset(node_type: str):
        asset = get_custom_module_asset(node_type)
        if not asset or not asset.is_file():
            raise HTTPException(status_code=404, detail="Custom node asset not found.")
        return FileResponse(
            str(asset),
            media_type=custom_module_media_type(asset),
            headers=custom_module_static_headers(asset, "asset"),
        )

    @core.get("/api/custom-modules/web/{module_folder}/{file_path:path}")
    def get_custom_module_web_asset(module_folder: str, file_path: str):
        target = resolve_custom_module_web_file(module_folder, file_path)
        if not target:
            raise HTTPException(status_code=404, detail="Custom module web asset not found.")
        return FileResponse(
            str(target),
            media_type=custom_module_media_type(target),
            headers=custom_module_static_headers(target, "web"),
        )

    return core


__all__ = [
    "PLUGIN_API_VERSION",
    "UIExtensionSpec",
    "register_module_router",
    "register_ui_extension",
    "discover_and_load_custom_modules",
    "mount_custom_module_routers",
    "create_custom_modules_router",
    "get_custom_modules_payload",
    "get_loaded_custom_modules",
    "get_custom_module_templates",
    "get_custom_module_locales",
    "get_custom_module_asset",
    "get_custom_module_routers",
    "get_custom_module_ui_extensions",
    "resolve_custom_module_web_file",
]
