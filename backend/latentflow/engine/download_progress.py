"""Live progress tracker for HuggingFace downloads and pre-training preparation phases.

Emits throttled WebSocket `phase_progress` events + periodic Engine Console logs
so the UI always shows a live progress bar, speed (MB/s), and status right after
the user clicks Play.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable


class LivePhaseReporter:
    """Thread-safe reporter usable from both async coroutines and `asyncio.to_thread(...)` workers."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        session: Any,
        broadcast: Callable[[dict[str, Any]], Awaitable[None]],
        emit_log: Callable[[Any, str, str], Awaitable[None]],
    ) -> None:
        self._loop = loop
        self._session = session
        self._broadcast = broadcast
        self._emit_log = emit_log
        self._last_emit = 0.0
        self._last_log_pct = -10.0

    async def _publish(self, event: dict[str, Any]) -> None:
        # A thread can schedule progress after the run has already finished.
        # Never let such an event revive a completed run in a connected browser.
        if self._session.status == "running":
            await self._broadcast(event)

    def report(
        self,
        phase: str,
        label: str,
        percent: float,
        detail: str = "",
        force: bool = False,
        log_line: bool = False,
    ) -> None:
        now = time.monotonic()
        pct = max(0.0, min(100.0, float(percent)))
        if not force and (now - self._last_emit) < 0.45 and pct < 100.0:
            return
        self._last_emit = now
        ev = {
            "type": "phase_progress",
            "tab_id": self._session.tab_id,
            "run_id": self._session.run_id,
            "phase": phase,
            "label": label,
            "percent": round(pct, 1),
            "detail": detail,
        }
        try:
            asyncio.run_coroutine_threadsafe(self._publish(ev), self._loop)
        except Exception:
            pass
        if log_line or (pct - self._last_log_pct >= 15.0) or (pct >= 100.0 and self._last_log_pct < 100.0):
            self._last_log_pct = pct
            msg = f"[{phase}] {label} — {pct:.0f}%" + (f" ({detail})" if detail else "")
            try:
                asyncio.run_coroutine_threadsafe(self._emit_log(self._session, "info", msg), self._loop)
            except Exception:
                pass

    def clear(self) -> None:
        ev = {
            "type": "phase_progress",
            "tab_id": self._session.tab_id,
            "run_id": self._session.run_id,
            "phase": None,
            "label": "",
            "percent": 100.0,
            "detail": "",
        }
        try:
            asyncio.run_coroutine_threadsafe(self._publish(ev), self._loop)
        except Exception:
            pass

    def make_hf_tqdm_class(self, label_prefix: str = "Downloading") -> type:
        """Return a tqdm-compatible class to pass to `hf_hub_download(..., tqdm_class=...)`."""
        reporter = self

        class _LiveHFTqdm:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.total = float(kwargs.get("total") or 0.0)
                self.n = float(kwargs.get("initial") or 0.0)
                self.desc = str(kwargs.get("desc") or label_prefix)
                self._t0 = time.monotonic()

            def update(self, n: float = 1.0) -> None:
                self.n += float(n)
                elapsed = max(time.monotonic() - self._t0, 1e-3)
                rate_mbs = (self.n / (1024 * 1024)) / elapsed
                if self.total > 0:
                    pct = (self.n / self.total) * 100.0
                    cur_gb = self.n / (1024 ** 3)
                    tot_gb = self.total / (1024 ** 3)
                    detail = (
                        f"{cur_gb:.2f} / {tot_gb:.2f} GB · {rate_mbs:.1f} MB/s"
                        if tot_gb >= 0.5
                        else f"{self.n / (1024 ** 2):.1f} / {self.total / (1024 ** 2):.1f} MB · {rate_mbs:.1f} MB/s"
                    )
                    reporter.report("downloading", self.desc, pct, detail)

            def set_description(self, desc: str = "", refresh: bool = True) -> None:
                self.desc = desc

            def close(self) -> None:
                if self.total > 0 and self.n >= self.total:
                    reporter.report("downloading", self.desc, 100.0, "Complete", force=True)

            def __enter__(self) -> "_LiveHFTqdm":
                return self

            def __exit__(self, *args: Any) -> None:
                self.close()

        return _LiveHFTqdm
