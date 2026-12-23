"""A module's node artwork (``assets/``) and translations (``locales/``), and how they are served.

Path checks: a directory or file is used only when its resolved target stays inside the module
folder, so a symlink cannot point outside it. Assets are looked up by name, never by a path from
the request. Served assets carry ``nosniff`` and a restrictive Content-Security-Policy, so an SVG
opened in its own tab cannot run script on the Studio origin.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("latentflow.custom_modules")

ASSET_CSP = "default-src 'none'; style-src 'unsafe-inline'; sandbox"
ASSET_HEADERS = {"X-Content-Type-Options": "nosniff", "Content-Security-Policy": ASSET_CSP}
_ASSET_EXTS = frozenset({".svg", ".gif", ".webp", ".png", ".jpg", ".jpeg"})

#: node titles, port labels and setting labels by name; ``tooltips`` maps an English description to its translation
LOCALE_SECTIONS = ("nodes", "ports", "params", "tooltips")

_CUSTOM_LOCALES: dict[str, dict[str, Any]] = {}
_CUSTOM_ASSETS: dict[str, Path] = {}


def _inside(path: Path, mod_dir: Path) -> Path | None:
    """``path`` resolved, or None when it leaves ``mod_dir``."""
    try:
        resolved = path.resolve()
        return resolved if resolved.is_relative_to(mod_dir.resolve()) else None
    except (OSError, ValueError):
        return None


def _module_files(mod_dir: Path, subdir: str, pattern: str) -> list[tuple[Path, Path]]:
    """``(file, resolved)`` for files in ``mod_dir/subdir`` matching ``pattern`` whose target stays inside the module."""
    directory = _inside(mod_dir / subdir, mod_dir)
    if directory is None or not directory.is_dir():
        return []
    out = []
    for f in sorted(directory.glob(pattern)):
        resolved = _inside(f, mod_dir)
        if resolved is None:
            logger.warning("[custom_modules] %s: %s leaves the module folder; ignored", mod_dir.name, f.name)
        elif resolved.is_file():
            out.append((f, resolved))
    return out


def merge_module_locales(mod_dir: Path) -> int:
    count = 0
    for lf, _ in _module_files(mod_dir, "locales", "*.json"):
        lang = lf.stem.lower()
        try:
            payload = json.loads(lf.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                continue
            bucket = _CUSTOM_LOCALES.setdefault(lang, {section: {} for section in LOCALE_SECTIONS})
            for section in LOCALE_SECTIONS:
                if isinstance(payload.get(section), dict):
                    bucket[section].update(payload[section])
            count += 1
        except Exception as exc:
            logger.warning("[custom_modules] Failed reading locale %s: %s", lf, exc)
    return count


def collect_module_assets(mod_dir: Path) -> int:
    count = 0
    for af, resolved in _module_files(mod_dir, "assets", "*"):
        if af.suffix.lower() in _ASSET_EXTS:
            _CUSTOM_ASSETS[af.stem] = resolved
            count += 1
    return count


def clear() -> None:
    _CUSTOM_LOCALES.clear()
    _CUSTOM_ASSETS.clear()


def get_custom_module_locales() -> dict[str, dict[str, Any]]:
    return _CUSTOM_LOCALES


def get_custom_module_asset(node_type: str) -> Path | None:
    return _CUSTOM_ASSETS.get(node_type)
