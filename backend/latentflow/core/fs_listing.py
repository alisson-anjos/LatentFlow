"""Fast, paged folder listings for the file browser.

A folder is read once with `os.scandir` (names and types, no per-file `stat` on most systems); only the page that is
sent is stat'ed, unless the order needs sizes or dates. Totals and counts by kind come with every page, so a folder
of 100 000 pictures opens as fast as a small one and its counts are still right."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from latentflow.engine.media import AUDIO_EXTS, IMAGE_EXTS, VIDEO_EXTS

MAX_LIMIT = 5000
# a request without paging asks for the old listing: the first 200 folders and 300 files by name
LEGACY_DIRS, LEGACY_FILES = 200, 300


@dataclass
class PageParams:
    offset: int = 0
    limit: int | None = None  # None: the old listing (LEGACY_DIRS / LEGACY_FILES)
    q: str = ""
    sort: str = "name"  # name | size | date
    order: str = "asc"  # asc | desc
    only: str = ""  # "" | dirs | files

    @property
    def paged(self) -> bool:
        return self.limit is not None


def page_params(offset: int = 0, limit: int | None = None, q: str = "", sort: str = "name", order: str = "asc",
                only: str = "") -> PageParams:
    return PageParams(
        offset=max(0, int(offset or 0)),
        limit=None if limit is None else max(0, min(int(limit), MAX_LIMIT)),
        q=(q or "").strip().casefold(),
        sort=sort if sort in {"name", "size", "date"} else "name",
        order="desc" if order == "desc" else "asc",
        only=only if only in {"dirs", "files"} else "",
    )


def kind_counts(names: list[str]) -> dict[str, int]:
    counts = {"images": 0, "videos": 0, "audio": 0, "captions": 0}
    for name in names:
        suffix = os.path.splitext(name)[1].lower()
        if suffix in IMAGE_EXTS:
            counts["images"] += 1
        elif suffix in VIDEO_EXTS:
            counts["videos"] += 1
        elif suffix in AUDIO_EXTS:
            counts["audio"] += 1
        elif suffix in {".txt", ".caption"}:
            counts["captions"] += 1
    return counts


def scan(folder: Path, keep: Callable[[os.DirEntry], bool] | None = None) -> tuple[list[os.DirEntry], list[os.DirEntry]]:
    """(folders, files) of a folder: hidden entries and databases left out, links followed, entries `keep` refuses
    skipped. Nothing is stat'ed here beyond what the type needs."""
    dirs: list[os.DirEntry] = []
    files: list[os.DirEntry] = []
    with os.scandir(folder) as entries:
        for entry in entries:
            name = entry.name
            if name.startswith(".") or name.lower().endswith(".db"):
                continue
            try:
                is_dir = entry.is_dir()
                is_file = not is_dir and entry.is_file()
            except OSError:
                continue
            if not (is_dir or is_file):
                continue
            try:
                if keep is not None and not keep(entry):
                    continue
            except (OSError, RuntimeError, ValueError):
                continue
            (dirs if is_dir else files).append(entry)
    return dirs, files


def _stat(entry: os.DirEntry) -> os.stat_result | None:
    try:
        return entry.stat()
    except OSError:
        return None


def _ordered(entries: list[os.DirEntry], params: PageParams, files: bool) -> list[os.DirEntry]:
    reverse = params.order == "desc"
    if params.sort == "date" or (params.sort == "size" and files):
        stats = {entry.name: _stat(entry) for entry in entries}

        def value(entry: os.DirEntry) -> float:
            st = stats[entry.name]
            if st is None:
                return 0.0
            return float(st.st_size) if params.sort == "size" else st.st_mtime

        return sorted(entries, key=lambda e: (value(e), e.name.casefold()), reverse=reverse)
    return sorted(entries, key=lambda e: e.name.casefold(), reverse=reverse and params.sort == "name")


def page(dirs: list[os.DirEntry], files: list[os.DirEntry], params: PageParams,
         make: Callable[[os.DirEntry, os.stat_result, bool], dict[str, Any] | None]) -> dict[str, Any]:
    """The page of a listing: folders first, then files, in the asked order; `make` builds one item from an entry and
    its stat (None skips it). Totals are after the search filter; counts are of the whole folder."""
    counts = {"dirs": len(dirs), "files": len(files), **kind_counts([entry.name for entry in files])}
    if params.q:
        dirs = [entry for entry in dirs if params.q in entry.name.casefold()]
        files = [entry for entry in files if params.q in entry.name.casefold()]
    if params.only == "dirs":
        files = []
    elif params.only == "files":
        dirs = []
    dirs, files = _ordered(dirs, params, False), _ordered(files, params, True)

    if params.paged:
        combined = [(entry, True) for entry in dirs] + [(entry, False) for entry in files]
        chosen = combined[params.offset:params.offset + params.limit]
        end = params.offset + len(chosen)
        next_offset = end if end < len(combined) else None
    else:
        chosen = [(entry, True) for entry in dirs[:LEGACY_DIRS]] + [(entry, False) for entry in files[:LEGACY_FILES]]
        next_offset = None

    page_dirs: list[dict[str, Any]] = []
    page_files: list[dict[str, Any]] = []
    for entry, is_dir in chosen:
        st = _stat(entry)
        if st is None:
            continue
        item = make(entry, st, is_dir)
        if item is not None:
            (page_dirs if is_dir else page_files).append(item)
    return {
        "dirs": page_dirs,
        "files": page_files,
        "total_dirs": len(dirs),
        "total_files": len(files),
        "counts": counts,
        "offset": params.offset if params.paged else 0,
        "next_offset": next_offset,
    }
