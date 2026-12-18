"""Bounded replay history. Only integer module IDs and step summaries leave the trainer."""
from collections import deque
import json


class ReplayHistory:
    def __init__(self, max_steps=64, max_bytes=2 * 1024 * 1024):
        self._frames = deque()
        self._limit = max_steps
        self._budget = max_bytes
        self._size = 0

    def append(self, trace, metric):
        if not trace.get("order") or trace["step"] != metric["step"]:
            return
        frame = {key: trace[key] for key in ("step", "order", "partial", "limited")}
        frame.update(loss=metric["loss"], ms=metric["step_ms"], vram=metric["vram_mb"])
        if metric.get("block_grads"):
            frame["grads"] = metric["block_grads"]
        try:
            data = json.dumps(frame, separators=(",", ":"), allow_nan=False).encode()
        except (ValueError, TypeError):
            # Diagnostics must never interrupt a step on non-finite metrics.
            return
        if len(data) > self._budget:
            return
        self._frames.append((frame["step"], data))
        self._size += len(data)
        while len(self._frames) > self._limit or self._size > self._budget:
            self._size -= len(self._frames.popleft()[1])

    def since(self, after):
        # Called on the same event loop as append. Send only newly recorded frames.
        return b"[" + b",".join(data for step, data in self._frames if step > after) + b"]"
