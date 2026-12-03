"""How a loss weight evolves over the training steps."""

from __future__ import annotations

import math

SCHEDULES = ("constant", "linear_warmup", "cosine_decay", "step_gate")


def scheduled_weight(kind: str, peak: float, step: int, total: int, start: int = 0, end: int = 0) -> float:
    """``linear_warmup`` ramps from ``start`` over a tenth of the run; ``step_gate`` switches on after ``start``."""
    if end and step > end:
        return 0.0
    # "Active From Step" only exists for the two schedules that show it in the UI
    if kind == "constant":
        return peak
    if kind == "step_gate":
        return peak if step > start else 0.0
    if kind == "linear_warmup":
        ramp = max(1, total // 10)
        return peak * min(1.0, max(0, step - start) / ramp)
    if kind == "cosine_decay":
        return peak * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / max(1, total))))
    raise RuntimeError(f"Unknown weight schedule '{kind}'. Available: {', '.join(SCHEDULES)}.")
