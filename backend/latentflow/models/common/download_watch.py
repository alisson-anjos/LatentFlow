"""How far a download is, measured by how much the cache has grown."""

from __future__ import annotations

import contextvars
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

#: (repository, bytes so far, bytes expected)
Listener = Callable[[str, int, int], None]
_LISTENER: contextvars.ContextVar[Listener | None] = contextvars.ContextVar("download_listener", default=None)


def listen(listener: Listener) -> None:
    """Report downloads made from this task (and the worker threads it starts) to ``listener``."""
    _LISTENER.set(listener)


def folder_bytes(folder: Path) -> int:
    total = 0
    for file in folder.rglob("*"):
        try:
            if not file.is_symlink() and file.is_file():
                total += file.stat().st_size
        except OSError:  # a part file renamed while we looked
            continue
    return total


@contextmanager
def watching(repo: str, folder: Path, expected: int, every: float = 1.5) -> Iterator[None]:
    listener = _LISTENER.get()
    if listener is None or expected <= 0:
        yield
        return
    start = folder_bytes(folder)
    done = threading.Event()

    def poll() -> None:
        while not done.wait(every):
            listener(repo, min(expected, max(0, folder_bytes(folder) - start)), expected)

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join(timeout=5)
