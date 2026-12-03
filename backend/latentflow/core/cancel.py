"""Stopping a run immediately.

A run sets its stop event as the current one; work started from it (including worker threads, which inherit the
context) is interrupted at the next checkpoint. Checkpoints are: the forward of every torch module (so loading
done, encoding, training, sampling, captioning and calibration all stop within one layer), each tensor read while
loading weights, and downloads. ``RunStopped`` is not an ``Exception`` on purpose, so error handling meant for
failures cannot swallow it.
"""

from __future__ import annotations

import contextvars
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator

_CURRENT: contextvars.ContextVar[Any] = contextvars.ContextVar("latentflow_stop_event", default=None)
_hook_installed = False


class RunStopped(BaseException):
    """The user pressed Stop."""


def check() -> None:
    event = _CURRENT.get()
    if event is not None and event.is_set():
        raise RunStopped()


def _install_hook() -> None:
    global _hook_installed
    if _hook_installed:
        return
    from torch.nn.modules.module import register_module_forward_pre_hook

    register_module_forward_pre_hook(lambda module, args: check())
    _hook_installed = True


@contextmanager
def scope(stop_event: Any) -> Iterator[None]:
    """Everything run inside (and in threads started from it) obeys ``stop_event``."""
    _install_hook()
    token = _CURRENT.set(stop_event)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def run_interruptible(work: Callable[[], Any], poll: float = 0.2) -> Any:
    """For blocking calls that cannot be asked to stop (downloads): on Stop the caller leaves at once, while the
    call finishes in the background and its result stays cached for next time."""
    if _CURRENT.get() is None:
        return work()
    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["value"] = work()
        except BaseException as exc:  # handed to the caller below
            outcome["error"] = exc

    thread = threading.Thread(target=contextvars.copy_context().run, args=(target,), daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(poll)
        check()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]
