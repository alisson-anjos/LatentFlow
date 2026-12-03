from __future__ import annotations

import importlib.util
import json
import logging
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

logger = logging.getLogger("latentflow.custom_modules")

_LOADED_MODULES: list[dict[str, Any]] = []
_CUSTOM_TEMPLATES: list[dict[str, Any]] = []
_CUSTOM_LOCALES: dict[str, dict[str, Any]] = {}
_CUSTOM_ASSETS: dict[str, Path] = {}
_INITIALIZED = False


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


def _read_pyproject_meta(mod_dir: Path) -> dict[str, Any]:
    pp = mod_dir / "pyproject.toml"
    if not pp.exists():
        return {}
    try:
        data = tomllib.loads(pp.read_text(encoding="utf-8"))
        proj = data.get("project") or {}
        return {
            "name": proj.get("name") or mod_dir.name,
            "version": proj.get("version") or "0.1.0",
            "description": proj.get("description") or "",
            "dependencies": proj.get("dependencies") or [],
        }
    except Exception as exc:
        logger.warning("[custom_modules] Could not parse %s: %s", pp, exc)
        return {}


def _maybe_install_requirements(mod_dir: Path) -> None:
    if os.environ.get("LATENTFLOW_AUTO_INSTALL_MODULES", "false").lower() != "true":
        return
    req_file = mod_dir / "requirements.txt"
    if not req_file.exists():
        return
    logger.info("[custom_modules] Installing requirements for %s...", mod_dir.name)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file)],
        check=False,
        timeout=300,
    )


def _merge_module_locales(mod_dir: Path) -> int:
    loc_dir = mod_dir / "locales"
    if not loc_dir.exists() or not loc_dir.is_dir():
        return 0
    count = 0
    for lf in sorted(loc_dir.glob("*.json")):
        lang = lf.stem.lower()
        try:
            payload = json.loads(lf.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                continue
            bucket = _CUSTOM_LOCALES.setdefault(lang, {"nodes": {}, "ports": {}, "params": {}})
            for section in ("nodes", "ports", "params"):
                if isinstance(payload.get(section), dict):
                    bucket[section].update(payload[section])
            count += 1
        except Exception as exc:
            logger.warning("[custom_modules] Failed reading locale %s: %s", lf, exc)
    return count


def _collect_module_templates(mod_dir: Path, mod_name: str) -> int:
    tpl_dir = mod_dir / "templates"
    if not tpl_dir.exists() or not tpl_dir.is_dir():
        return 0
    added = 0
    for tf in sorted(tpl_dir.glob("*.json")):
        try:
            tpl = json.loads(tf.read_text(encoding="utf-8"))
            if isinstance(tpl, dict) and "nodes" in tpl:
                tpl.setdefault("badge", f"Plugin · {mod_name}")
                tpl["_source_module"] = mod_name
                _CUSTOM_TEMPLATES.append(tpl)
                added += 1
        except Exception as exc:
            logger.warning("[custom_modules] Failed loading template %s: %s", tf, exc)
    return added


def _collect_module_assets(mod_dir: Path) -> int:
    asset_dir = mod_dir / "assets"
    if not asset_dir.exists() or not asset_dir.is_dir():
        return 0
    count = 0
    for af in sorted(asset_dir.iterdir()):
        if af.is_file() and af.suffix.lower() in {".svg", ".gif", ".webp", ".png", ".jpg", ".jpeg"}:
            _CUSTOM_ASSETS[af.stem] = af.resolve()
            count += 1
    return count


def discover_and_load_custom_modules(force_reload: bool = False) -> list[dict[str, Any]]:
    """Auto-discovers and loads all ComfyUI-style custom modules from custom_modules/ and workspace/custom_modules/.
    Folders starting with '_' or '.' are skipped (used for _example_module reference templates).
    """
    global _INITIALIZED
    if _INITIALIZED and not force_reload:
        return list(_LOADED_MODULES)

    _LOADED_MODULES.clear()
    _CUSTOM_TEMPLATES.clear()
    _CUSTOM_LOCALES.clear()
    _CUSTOM_ASSETS.clear()

    seen_names: set[str] = set()
    for root in get_custom_module_roots():
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or entry.name.startswith(("_", ".")):
                continue
            if entry.name in seen_names:
                continue
            seen_names.add(entry.name)

            meta = _read_pyproject_meta(entry)
            mod_name = str(meta.get("name") or entry.name)
            init_py = entry / "__init__.py"
            has_reqs = (entry / "requirements.txt").exists()

            record: dict[str, Any] = {
                "folder": entry.name,
                "name": mod_name,
                "version": str(meta.get("version") or "0.1.0"),
                "description": str(meta.get("description") or ""),
                "path": str(entry),
                "has_requirements": has_reqs,
                "has_pyproject": (entry / "pyproject.toml").exists(),
                "status": "loaded",
                "error": None,
                "templates_loaded": 0,
                "locales_loaded": 0,
            }

            if init_py.exists():
                try:
                    _maybe_install_requirements(entry)
                    mod_key = f"latentflow_custom_{entry.name.replace('-', '_')}"
                    spec = importlib.util.spec_from_file_location(
                        mod_key,
                        str(init_py),
                        submodule_search_locations=[str(entry)],
                    )
                    if spec and spec.loader:
                        module = importlib.util.module_from_spec(spec)
                        sys.modules[mod_key] = module
                        spec.loader.exec_module(module)
                except ModuleNotFoundError as exc:
                    record["status"] = "missing_dependency"
                    hint = f" Run: pip install -r {entry / 'requirements.txt'}" if has_reqs else ""
                    record["error"] = f"Missing dependency '{exc.name}'.{hint}"
                    logger.warning("[custom_modules] %s: %s", entry.name, record["error"])
                except Exception as exc:
                    record["status"] = "error"
                    record["error"] = str(exc)
                    logger.warning("[custom_modules] Failed loading '%s': %s", entry.name, exc)

            record["templates_loaded"] = _collect_module_templates(entry, mod_name)
            record["locales_loaded"] = _merge_module_locales(entry)
            record["assets_loaded"] = _collect_module_assets(entry)
            _LOADED_MODULES.append(record)

    _INITIALIZED = True
    return list(_LOADED_MODULES)


def get_loaded_custom_modules() -> list[dict[str, Any]]:
    return list(_LOADED_MODULES)


def get_custom_module_templates() -> list[dict[str, Any]]:
    return list(_CUSTOM_TEMPLATES)


def get_custom_module_locales() -> dict[str, dict[str, Any]]:
    return _CUSTOM_LOCALES


def get_custom_module_asset(node_type: str) -> Path | None:
    return _CUSTOM_ASSETS.get(node_type)
