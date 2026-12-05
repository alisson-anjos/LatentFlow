"""Model locations: folders outside the workspace that already hold models (ComfyUI, A1111 / Forge, SwarmUI, a
Hugging Face cache, any folder). They are read-only roots: nothing is copied, linked or moved.

User locations live in `app_config` under `model_locations`. `LATENTFLOW_MODEL_LOCATIONS` (paths separated by
`os.pathsep`) adds operator locations that are always present; `LATENTFLOW_MODEL_LOCATIONS_LOCKED=true` freezes the
list so that only the operator locations apply."""

from __future__ import annotations

import hashlib
import itertools
import os
import platform
import sqlite3
import sys
from pathlib import Path, PurePath
from typing import Any, NamedTuple

from latentflow.core.database import db_get_config, db_set_config, get_db_path

CONFIG_KEY = "model_locations"
ENV_PATHS = "LATENTFLOW_MODEL_LOCATIONS"
ENV_LOCKED = "LATENTFLOW_MODEL_LOCATIONS_LOCKED"
KINDS = ("comfyui", "a1111", "swarmui", "huggingface_cache", "folder")
MAX_LOCATIONS = 64
REPO_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE_DIR = REPO_ROOT / "workspace"

_POSIX_SYSTEM = ("/etc", "/proc", "/sys", "/dev", "/boot", "/root", "/var", "/usr", "/bin", "/sbin", "/lib*", "/run",
                 "/private/etc", "/private/var", "/System")
_POSIX_EXEMPT = ("/run/media",)  # udisks2 mounts removable and secondary drives under /run/media/<user>/<label>


class Readable(NamedTuple):
    requested: Path  # the absolute path as asked for: its name and suffix are the file's (an HF blob has none)
    resolved: Path  # the real file, inside `root`
    root: Path
    location: dict[str, Any]


# ---- pure rules (PurePath only, so Windows logic is testable with PureWindowsPath) ----

def _inside(path: PurePath, root: PurePath) -> bool:
    return path == root or path.is_relative_to(root)


def _matches(path: PurePath, entry: PurePath) -> bool:
    """`entry` may end in `*`: `/lib*` covers `/lib`, `/lib64`; `C:/Program Files*` covers `Program Files (x86)`."""
    if not entry.name.endswith("*"):
        return _inside(path, entry)
    base = entry.parent
    if path == base or not path.is_relative_to(base):
        return False
    return path.relative_to(base).parts[0].casefold().startswith(entry.name[:-1].casefold())


def plain(path: PurePath) -> PurePath:
    r"""A Windows path without its `\\?\` / `\\.\` prefix, which would hide the drive from every rule."""
    text = str(path)
    if text.startswith("\\\\?\\UNC\\"):
        return type(path)("\\\\" + text[8:])
    if text.startswith(("\\\\?\\", "\\\\.\\")):
        return type(path)(text[4:])
    return path


def _fold(path: PurePath) -> PurePath:
    return type(path)(str(path).casefold())


def refusal(path: PurePath, *, home: PurePath, system: list[PurePath], dot_allowed: list[PurePath],
            workspace: PurePath, protected: list[PurePath], repo: PurePath | None = None,
            exempt: list[PurePath] = (), drive_parents: list[PurePath] = (), fold: bool = False) -> str | None:
    """Why a resolved folder cannot be a model location, or None. `fold` compares without case (macOS);
    `drive_parents` hold drive roots one level down (`/mnt` on WSL)."""
    path = plain(path)
    if fold:
        path, home, workspace = _fold(path), _fold(home), _fold(workspace)
        repo = _fold(repo) if repo is not None else None
        system, dot_allowed, protected, exempt, drive_parents = (
            [_fold(item) for item in items] for items in (system, dot_allowed, protected, exempt, drive_parents))
    if path.parent == path or (path.parent in drive_parents and len(path.name) == 1):
        return "A drive, filesystem root or network share root is too broad: choose the models folder itself."
    if path == home:
        return "Your home folder is too broad: choose the models folder inside it."
    if _inside(home, path):
        return "This folder holds your home folder: choose the models folder itself."
    if _inside(path, workspace):
        return "This folder is inside the workspace already: it shows in the file browser without a location."
    if any(_inside(item, path) for item in protected):
        return "This folder contains LatentFlow's workspace, database or code: choose a folder that holds only models."
    if repo is not None and _inside(path, repo):
        return "This folder is inside LatentFlow's own folder: choose a folder that holds only models."
    if not any(path.is_relative_to(item) and path != item for item in exempt):
        for entry in system:
            if _matches(path, entry) and not (_matches(home, entry) and _inside(path, home)):
                return f"{entry} is a system folder."
            if not entry.name.endswith("*") and _inside(entry, path):
                return f"This folder holds the system folder {entry}: choose the models folder itself."
    if path.is_relative_to(home):
        first = path.relative_to(home).parts[0]
        if first.startswith(".") and not any(_inside(path, allowed) for allowed in dot_allowed):
            return f"Hidden folders in your home ({first}) hold keys and settings: they cannot be a model location."
    return None


# ---- this server's rules ----

def _hf_hub_cache(home: Path) -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return home / ".cache" / "huggingface" / "hub"


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError):
        return path


def _is_wsl() -> bool:
    return sys.platform.startswith("linux") and (
        bool(os.environ.get("WSL_DISTRO_NAME")) or "microsoft" in platform.release().casefold())


def _rules() -> dict[str, Any]:
    home = _resolved(Path.home())
    drive_parents: list[Path] = []
    if os.name == "nt":
        drive = Path(os.environ.get("SystemDrive", "C:") + "\\")
        system = [Path(os.environ.get("SystemRoot") or drive / "Windows"), drive / "Program Files*"]
        system += [Path(os.environ[key]) for key in ("APPDATA", "LOCALAPPDATA") if os.environ.get(key)]
    else:
        system = [Path(item) for item in _POSIX_SYSTEM]
        if _is_wsl():  # Windows drives are mounted at /mnt/<letter>
            drive_parents = [Path("/mnt")]
            system += [Path("/mnt/c/Windows"), Path("/mnt/c/Program Files*")]
    system = [entry if entry.name.endswith("*") else _resolved(entry) for entry in system]
    dot_allowed = [home / ".cache" / "huggingface", _hf_hub_cache(home)]
    if os.environ.get("HF_HOME"):
        dot_allowed.append(Path(os.environ["HF_HOME"]).expanduser())
    return {
        "home": home,
        "system": system,
        "dot_allowed": [_resolved(item) for item in dot_allowed],
        "workspace": _resolved(WORKSPACE_DIR),
        "protected": [_resolved(WORKSPACE_DIR), _resolved(get_db_path()), _resolved(REPO_ROOT)],
        "repo": _resolved(REPO_ROOT),
        "exempt": [Path(item) for item in _POSIX_EXEMPT] if os.name != "nt" else [],
        "drive_parents": drive_parents,
        "fold": sys.platform == "darwin",  # APFS and HFS+ ignore case by default
    }


def validate_path(raw: str, *, must_exist: bool = True,
                  rules: dict[str, Any] | None = None) -> tuple[Path | None, str | None]:
    """(resolved folder, None) or (None, a reason a person can read). With `must_exist=False` a folder that cannot
    be reached (missing, offline share, no access) is judged by its path alone."""
    text = (raw or "").strip()
    if not text:
        return None, "Enter the full path of a folder."
    path = Path(str(plain(Path(text)))).expanduser()
    if not path.is_absolute():
        return None, "Use a full (absolute) path."
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_dir():
            return None, "This is a file, not a folder."
    except (OSError, RuntimeError, ValueError) as exc:
        if must_exist:
            return None, "Folder not found." if isinstance(exc, FileNotFoundError) else f"Cannot open this folder: {exc}"
        resolved = _resolved(path)
    reason = refusal(resolved, **(rules or _rules()))
    return (None, reason) if reason else (resolved, None)


def location_id(path: Path) -> str:
    return "loc-" + hashlib.sha1(os.path.normcase(str(path)).encode("utf-8")).hexdigest()[:12]


def default_name(path: PurePath) -> str:
    """The folder's name, or its parent's when the folder is a generic `models` / `hub` (`ComfyUI/models` -> ComfyUI)."""
    if path.name.casefold() in {"models", "hub"} and path.parent.name:
        return path.parent.name
    return path.name or str(path)


def guess_kind(path: Path) -> str:
    """Kind of a models folder from its sub-folders; `folder` when nothing is recognised."""
    try:
        names = {child.name.casefold() for child in itertools.islice(path.iterdir(), 500) if child.is_dir()}
    except OSError:
        return "folder"
    if any(name.startswith(("models--", "datasets--")) for name in names):
        return "huggingface_cache"
    if names & {"checkpoints", "diffusion_models", "unet"}:
        return "comfyui"
    if "stable-diffusion" in names:
        return "swarmui" if "swarm" in path.parent.name.casefold() else "a1111"
    return "folder"


def is_locked() -> bool:
    return os.environ.get(ENV_LOCKED, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_paths() -> list[str]:
    return [item.strip() for item in os.environ.get(ENV_PATHS, "").split(os.pathsep) if item.strip()]


def _stored() -> list[dict[str, Any]]:
    try:
        raw = db_get_config(CONFIG_KEY)
    except sqlite3.Error:  # a database not initialised yet holds no locations
        return []
    return [item for item in raw if isinstance(item, dict) and item.get("path")] if isinstance(raw, list) else []


def _exists(path: str) -> bool:
    try:
        return Path(path).is_dir()
    except (OSError, ValueError):
        return False


def list_locations(*, guess: bool = False) -> list[dict[str, Any]]:
    """Operator locations first, then the user's (none when locked). Each entry: id, name, path (resolved now when
    reachable), kind, enabled, source (env / user), locked, exists, error (why it is not used, or None). The kind of
    an operator location is guessed from its sub-folders only with `guess` (Settings), not on every browse."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    rules = _rules()
    for text in _env_paths():
        path, error = validate_path(text, must_exist=False, rules=rules)
        shown = path or Path(text).expanduser()
        loc_id = location_id(shown)
        if loc_id in seen:
            continue
        seen.add(loc_id)
        out.append({"id": loc_id, "name": default_name(shown), "path": str(shown),
                    "kind": guess_kind(shown) if path and guess else "folder", "enabled": True, "source": "env",
                    "locked": True, "error": error})
    if not is_locked():
        for item in _stored():
            path, error = validate_path(str(item["path"]), must_exist=False, rules=rules)
            shown = path or Path(str(item["path"]))
            loc_id = location_id(shown)
            if loc_id in seen:
                continue
            seen.add(loc_id)
            kind = item.get("kind") if item.get("kind") in KINDS else "folder"
            out.append({"id": loc_id, "name": str(item.get("name") or default_name(shown)), "path": str(shown),
                        "kind": kind, "enabled": bool(item.get("enabled", True)), "source": "user",
                        "locked": False, "error": error})
    for loc in out:
        loc["exists"] = _exists(loc["path"])
    return out


def save_user_locations(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace the user's list. Returns the problems ({index, path, reason}); nothing is saved when there is one.
    Entries that repeat an operator location are dropped. A folder already saved may be missing (drive unplugged) or
    refused by rules that changed since: it stays listed with its error and is never read."""
    if is_locked():
        raise PermissionError("Model locations are fixed by the server.")
    if len(items) > MAX_LOCATIONS:
        return [{"index": MAX_LOCATIONS, "path": "", "reason": f"At most {MAX_LOCATIONS} locations."}]
    env_ids = {loc["id"] for loc in list_locations() if loc["source"] == "env"}
    saved = {os.path.normcase(str(item["path"])) for item in _stored()}
    rules = _rules()
    cleaned: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        raw = str(item.get("path") or "").strip()
        known = os.path.normcase(raw) in saved
        path, reason = validate_path(raw, must_exist=not known, rules=rules)
        if reason is not None and known:  # saved before, refused now: kept (never read) so it cannot block other edits
            path, reason = Path(raw), None
        kind = item.get("kind") or "folder"
        if reason is None and kind not in KINDS:
            reason = f"Unknown kind {kind!r}: use one of {', '.join(KINDS)}."
        if reason is None and location_id(path) in seen:
            reason = "This folder is in the list twice."
        if reason is not None:
            errors.append({"index": index, "path": raw, "reason": reason})
            continue
        loc_id = location_id(path)
        if loc_id in env_ids:
            continue
        seen.add(loc_id)
        name = str(item.get("name") or "").strip()[:120] or default_name(path)
        cleaned.append({"id": loc_id, "name": name, "path": str(path), "kind": kind,
                        "enabled": bool(item.get("enabled", True))})
    if not errors:
        db_set_config(CONFIG_KEY, cleaned)
    return errors


# ---- containment ----

def readable_roots() -> list[tuple[Path, dict[str, Any]]]:
    """Enabled, valid, present locations resolved now (by `list_locations`), deepest first."""
    roots = [(Path(loc["path"]), loc) for loc in list_locations() if loc["enabled"] and not loc["error"] and loc["exists"]]
    return sorted(roots, key=lambda pair: len(pair[0].parts), reverse=True)


def root_of(resolved: Path, roots: list[tuple[Path, dict[str, Any]]]) -> tuple[Path, dict[str, Any]] | None:
    return next(((root, loc) for root, loc in roots if _inside(resolved, root)), None)


def _absolute(raw: str) -> Path | None:
    text = (raw or "").strip()
    if not text:
        return None
    path = Path(text)
    return path if path.is_absolute() else None


def resolve_readable(raw: str, roots: list[tuple[Path, dict[str, Any]]] | None = None) -> Readable | None:
    """An absolute path whose real target (symlinks and junctions followed) is inside an enabled location."""
    requested = _absolute(raw)
    if requested is None:
        return None
    roots = readable_roots() if roots is None else roots
    if not roots:
        return None
    try:
        resolved = requested.resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    hit = root_of(resolved, roots)
    if hit is None or any(part.startswith(".") for part in resolved.relative_to(hit[0]).parts):
        return None  # hidden files and folders stay hidden, as in the listing
    return Readable(requested, resolved, *hit)


def is_location_path(raw: str) -> bool:
    """An absolute path under any configured location (enabled or not), by its text or its real target: writing
    endpoints refuse it."""
    requested = _absolute(raw)
    if requested is None:
        return False
    locations = list_locations()
    if not locations:
        return False
    candidates = {Path(os.path.normpath(requested)), _resolved(requested)}
    roots = {Path(loc["path"]) for loc in locations} | {_resolved(Path(loc["path"])) for loc in locations}
    return any(_inside(path, root) for path in candidates for root in roots)


# ---- presets ----

def _preset_candidates() -> list[tuple[str, str, Path]]:
    home = Path.home()
    out = [("huggingface_cache", "Hugging Face cache", _hf_hub_cache(home))]
    bases = [home, home / "Documents"] + ([] if os.name == "nt" else [Path("/workspace")])
    for base in bases:
        out += [
            ("comfyui", "ComfyUI", base / "ComfyUI" / "models"),
            ("a1111", "Stable Diffusion WebUI", base / "stable-diffusion-webui" / "models"),
            ("a1111", "Forge", base / "stable-diffusion-webui-forge" / "models"),
            ("a1111", "reForge", base / "stable-diffusion-webui-reForge" / "models"),
            ("swarmui", "SwarmUI", base / "SwarmUI" / "Models"),
        ]
    return out


def detect_presets() -> list[dict[str, Any]]:
    """Well-known model folders that exist on this server; never scans the disk."""
    added = {loc["id"] for loc in list_locations()}
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for kind, name, candidate in _preset_candidates():
        if not _exists(str(candidate)):
            continue
        path, reason = validate_path(str(candidate))
        shown = path or candidate
        loc_id = location_id(shown)
        if loc_id in seen:
            continue
        seen.add(loc_id)
        out.append({"id": loc_id, "kind": kind, "name": name, "path": str(shown), "ok": reason is None,
                    "reason": reason, "added": loc_id in added})
    return out
