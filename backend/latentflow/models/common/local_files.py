"""Files already on this machine that stand in for downloads, for example the models of a ComfyUI install.

``workspace/local_files.json`` (or the file named by ``LATENTFLOW_LOCAL_FILES``)::

    {"owner/repo": {"path/in/repo.safetensors": "/models/file.safetensors",
                    "text_encoder": "/models/encoder.safetensors"}}

A key that names a file replaces that file. A key that names a folder (``""`` is the repository root) replaces
all the weights of that folder; its configuration and tokenizer files still come from the repository."""

from __future__ import annotations

import json
import os
from pathlib import Path

_DEFAULT = Path(__file__).resolve().parents[4] / "workspace" / "local_files.json"


def map_file() -> Path:
    return Path(os.environ.get("LATENTFLOW_LOCAL_FILES") or _DEFAULT)


def mapping_for(repo: str) -> dict[str, Path]:
    source = map_file()
    if not source.is_file():
        return {}
    try:
        entries = json.loads(source.read_text(encoding="utf-8")).get(repo, {})
    except (json.JSONDecodeError, AttributeError) as exc:
        raise RuntimeError(f"{source} is not a valid local files map: {exc}") from exc
    found = {key.strip("/"): Path(value).expanduser() for key, value in entries.items()}
    missing = [str(path) for path in found.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"{source}: local file not found for {repo}: {', '.join(missing)}")
    return found


def link(target: Path, source: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        target.unlink()
    target.symlink_to(source.resolve())


def compose(repo: str, downloaded: Path | None, folders: dict[str, Path]) -> Path:
    """A folder that looks like the repository: its other files, with the local weights in their folders."""
    view = _DEFAULT.parent / "cache" / "local_repos" / repo.replace("/", "--")
    if downloaded:
        for file in downloaded.rglob("*"):
            relative = file.relative_to(downloaded)
            replaced = file.suffix == ".safetensors" and relative.parent.as_posix().strip(".") in folders
            if file.is_file() and not replaced:
                link(view / relative, file)
    for folder, source in folders.items():
        for stale in (view / folder).glob("*.safetensors"):
            stale.unlink()
        link(view / folder / "model.safetensors", source)
    return view
