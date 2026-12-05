"""Live progress of an encoder calibration: the phase bar, and the encoder node that is working."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable, Sequence

from latentflow.engine.download_progress import LivePhaseReporter


class EncoderProgress:
    """Progress of one encoder, mapped to the ``low``-``high`` part of the whole run. Called from a worker thread."""

    def __init__(self, loop: asyncio.AbstractEventLoop, session: Any, broadcast: Callable[[dict], Awaitable[None]],
                 reporter: LivePhaseReporter, node_id: str | None, label: str, low: float, high: float,
                 dataset_node: str | None = None, prompts: Sequence[str] = ()) -> None:
        self.loop, self.session, self.broadcast, self.reporter = loop, session, broadcast, reporter
        self.node_id, self.label, self.low, self.high = node_id, label, low, high
        self.dataset_node, self.prompts = dataset_node, prompts
        self._extraction_started = None
        self._last_extraction_log = None

    def _send(self, event: dict) -> None:
        asyncio.run_coroutine_threadsafe(
            self.broadcast({"tab_id": self.session.tab_id, "run_id": self.session.run_id, **event}), self.loop)

    def _show(self, phase: str, what: str, done: int, total: int, share: tuple[float, float],
              detail: str = "", log_line: bool = False) -> None:
        start, end = share
        percent = self.low + (self.high - self.low) * (start + (end - start) * done / max(1, total))
        detail = detail or f"{done}/{total}"
        self.reporter.report(phase, f"{self.label}: {what}", percent, detail,
                             force=done == total or done % 4 == 0, log_line=log_line)
        cards = {}
        if self.node_id:
            cards[self.node_id] = self._card(what, detail, done / max(1, total))
        if self.dataset_node and phase == "extracting" and 0 < done <= len(self.prompts):
            text = self.prompts[done - 1]
            cards[self.dataset_node] = self._card("Prompt", f"{done}/{total}", done / max(1, total), {"caption": text[:300]})
        if not cards:
            return
        for node_id in cards:
            self._send({"type": "node_pulse", "node_id": node_id, "step": done})
        self._send({"type": "step_metrics", "no_loss": True, "step": done, "max_steps": total, "loss": 0.0,
                    "grad_norm": 0.0, "lr": 0.0, "psnr": 0.0, "vram_mb": 0, "step_ms": 0.0, "per_node": cards})

    @staticmethod
    def _card(label: str, value: str, share: float, details: dict | None = None) -> dict:
        return {"primary_label": label, "primary_value": value, "chart_key": "progress", "chart_value": share,
                "step_ms": 0.0, "load_ms": 0.0, "vram_mb": 0, "details": details or {}}

    def loading(self, done: int, total: int) -> None:
        self._show("loading", "Loading layers", done, total, (0.0, 0.4))

    def features(self, done: int, total: int) -> bool:
        """False asks the extraction to stop."""
        now = time.monotonic()
        if self._extraction_started is None:
            self._extraction_started = now
        elapsed = now - self._extraction_started
        detail = f"{done}/{total}"
        if elapsed > 0 and done:
            rate = done / elapsed
            remaining = round(max(0, total - done) / rate)
            elapsed_seconds = round(elapsed)
            detail += (
                f" · {rate:.2f} prompts/s · elapsed {elapsed_seconds // 60}m {elapsed_seconds % 60:02d}s"
                f" · ETA {remaining // 60}m {remaining % 60:02d}s"
            )
        log_line = self._last_extraction_log is None or now - self._last_extraction_log >= 60 or done == total
        if log_line:
            self._last_extraction_log = now
        self._show("extracting", "Prompts", done, total, (0.4, 1.0), detail, log_line)
        return not self.session.stop_event.is_set()
