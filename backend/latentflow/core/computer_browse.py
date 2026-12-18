"""Read-only browsing of any folder on the machine that runs LatentFlow, so a dataset kept in some other folder can be
found and picked without copying it into the workspace.

Nothing outside the workspace is ever written: the writing endpoints stay jailed to the workspace. System folders,
hidden folders (keys and settings live there) and LatentFlow's own folder are refused, in the listing and when asked
for by path. `LATENTFLOW_BROWSE_COMPUTER=false` turns it off; it is off by default when the operator locked the model
locations (`LATENTFLOW_MODEL_LOCATIONS_LOCKED=true`), as on a shared server."""

from __future__ import annotations

import os
from pathlib import Path, PurePath
from typing import Any

from latentflow.core import model_locations as registry

ENV = "LATENTFLOW_BROWSE_COMPUTER"
LOCATION = {"id": "computer", "name": "This computer"}


def enabled() -> bool:
    value = os.environ.get(ENV, "").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return not registry.is_locked()


def refusal(path: PurePath, *, home: PurePath, system: list[PurePath], dot_allowed: list[PurePath],
            workspace: PurePath, repo: PurePath, exempt: list[PurePath] = (), fold: bool = False,
            **_: Any) -> str | None:
    """Why a resolved path cannot be browsed, or None. Unlike a model location any folder may be listed, the drive
    root included; the folders that hold the system, keys or LatentFlow itself may not."""
    path = registry.plain(path)
    if fold:
        path, home, workspace, repo = (registry._fold(item) for item in (path, home, workspace, repo))
        system, dot_allowed, exempt = ([registry._fold(item) for item in items] for items in (system, dot_allowed, exempt))
    if any(part.startswith(".") for part in path.parts[1:]) and not any(
            registry._inside(path, allowed) for allowed in dot_allowed):
        return "Hidden folders hold keys and settings: they cannot be browsed."
    if not any(path.is_relative_to(item) and path != item for item in exempt):
        for entry in system:
            if registry._matches(path, entry) and not (registry._matches(home, entry) and registry._inside(path, home)):
                return f"{entry} is a system folder."
    if registry._inside(path, repo) and not registry._inside(path, workspace):
        return "LatentFlow's own folder cannot be browsed; the workspace can."
    return None


class Rules:
    """The rules of this server, computed once per listing."""

    def __init__(self) -> None:
        self.rules = registry._rules()

    def allows(self, resolved: Path) -> bool:
        if resolved.suffix.lower() == ".db":
            return False
        return refusal(resolved, **self.rules) is None

    def is_workspace(self, resolved: Path) -> bool:
        return registry._inside(resolved, self.rules["workspace"])

    def child_check(self, folder: Path):
        """A fast test for the entries of an allowed folder. A child of an allowed folder is allowed too, except a
        link (its target is checked), a database, or a name some rule points at in this very folder (`/etc` in `/`,
        LatentFlow's folder in its parent): only those get the full, slower check."""
        fold = self.rules["fold"]
        folders = {folder, registry._resolved(folder)}
        names: set[str] = set()
        prefixes: list[str] = []
        for entry in [*self.rules["system"], self.rules["repo"], self.rules["workspace"]]:
            if entry.parent in folders or (fold and registry._fold(entry.parent) in {registry._fold(f) for f in folders}):
                if entry.name.endswith("*"):
                    prefixes.append(entry.name[:-1].casefold())
                else:
                    names.add(entry.name.casefold())
        prefixes_t = tuple(prefixes)

        def keep(entry: os.DirEntry) -> bool:
            if entry.is_symlink():
                return self.allows(Path(entry.path).resolve(strict=True)) and self.allows(Path(entry.path))
            name = entry.name.casefold()
            if name in names or (prefixes_t and name.startswith(prefixes_t)):
                return self.allows(Path(entry.path))
            return True

        return keep


def resolve(raw: str, rules: Rules | None = None) -> registry.Readable | None:
    """An absolute path anywhere on the machine that may be browsed (both as written and as its real target), as a
    read-only Readable whose root is the drive or filesystem root; None when browsing is off, the path is relative or
    inside the workspace (the workspace browser handles it), or it is refused."""
    if not enabled():
        return None
    text = (raw or "").strip()
    if not text:
        return None
    requested = Path(str(registry.plain(Path(text)))).expanduser()
    if not requested.is_absolute():
        return None
    rules = rules or Rules()
    try:
        resolved = requested.resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    written = Path(os.path.normpath(requested))
    if rules.is_workspace(resolved) or not rules.allows(resolved) or not rules.allows(written):
        return None
    return registry.Readable(requested, resolved, Path(resolved.anchor), LOCATION)


def shortcuts() -> list[dict[str, Any]]:
    """Home and the machine's root(s): on Windows every drive present, on WSL also the Windows drives."""
    if not enabled():
        return []
    rules = Rules()
    items: list[dict[str, Any]] = []
    home = Path.home()
    if rules.allows(registry._resolved(home)):
        items.append({"label": "Home", "rel": str(home), "location_id": "computer:home", "read_only": True})
    if os.name == "nt":
        import string

        roots = [Path(f"{letter}:\\") for letter in string.ascii_uppercase if Path(f"{letter}:\\").exists()]
        items += [{"label": str(root).rstrip("\\"), "rel": str(root), "location_id": f"computer:{root}",
                   "read_only": True} for root in roots]
    else:
        items.append({"label": "Computer", "rel": "/", "location_id": "computer:/", "read_only": True})
        if registry._is_wsl() and Path("/mnt").is_dir():
            items.append({"label": "Windows drives", "rel": "/mnt", "location_id": "computer:/mnt", "read_only": True})
    return items


def explain(raw: str) -> str | None:
    """Why an absolute path outside the workspace and the model locations was not opened, for the file browser."""
    text = (raw or "").strip()
    if not text or not Path(text).expanduser().is_absolute():
        return None
    if not enabled():
        return f"Browsing folders outside the workspace is turned off on this server ({ENV})."
    rules = Rules()
    path = Path(str(registry.plain(Path(text)))).expanduser()
    resolved = registry._resolved(path)
    if rules.is_workspace(resolved):
        return None
    reason = refusal(resolved, **rules.rules) or refusal(Path(os.path.normpath(path)), **rules.rules)
    if reason:
        return reason
    return None if resolved.exists() else "Folder not found."


CAPTION_SUFFIXES = (".txt", ".caption")


def readable_file(path: Path) -> bool:
    """Whether a file of a browsed folder may be opened: only dataset media and caption text, never other files
    (configs, keys, notes) that happen to sit in a folder outside the workspace. Names are still listed."""
    from latentflow.engine.media import AUDIO_EXTS, IMAGE_EXTS, VIDEO_EXTS

    suffix = path.suffix.lower()
    return suffix in IMAGE_EXTS or suffix in VIDEO_EXTS or suffix in AUDIO_EXTS or suffix in CAPTION_SUFFIXES
