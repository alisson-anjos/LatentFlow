"""Pure-Python condition evaluation for LatentFlow training control-flow nodes.

Zero external dependencies and O(1) per step so conditional routing, gating, and
guard rails add negligible overhead (<0.01 ms/step) and zero overhead when unwired.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TrainingState:
    """Live snapshot of training progress evaluated by control-flow conditions."""

    step: int
    max_steps: int
    epoch: float = 0.0
    loss: float | None = None
    ema_loss: float | None = None
    best_ema_loss: float | None = None
    grad_norm: float | None = None

    @property
    def progress(self) -> float:
        if self.max_steps <= 1:
            return 1.0 if self.step >= 1 else 0.0
        return max(0.0, min(1.0, (self.step - 1) / (self.max_steps - 1)))


_LATCHABLE_CONDITIONS = {"ema_loss_lte", "ema_loss_gte", "grad_norm_gte"}


def _float_param(params: dict[str, Any], key: str, default: float) -> float:
    raw = params.get(key)
    return default if raw is None or raw == "" else float(raw)


def _int_param(params: dict[str, Any], key: str, default: int) -> int:
    raw = params.get(key)
    return default if raw is None or raw == "" else int(raw)


def eval_condition(params: dict[str, Any], state: TrainingState) -> bool:
    """Evaluate a node's condition rule against the current training state."""
    kind = str(params.get("condition", "step_gte") or "step_gte")
    if kind == "step_gte":
        return state.step >= max(1, _int_param(params, "switch_step", 500))
    if kind == "progress_gte":
        threshold = max(0.0, min(1.0, _float_param(params, "switch_progress", 0.5)))
        return state.progress >= threshold
    if kind == "ema_loss_lte":
        if state.ema_loss is None:
            return False
        threshold = _float_param(params, "loss_threshold", 0.10)
        return state.ema_loss <= threshold
    if kind == "ema_loss_gte":
        if state.ema_loss is None:
            return False
        threshold = _float_param(params, "loss_threshold", 0.10)
        return state.ema_loss >= threshold
    if kind == "grad_norm_gte":
        if state.grad_norm is None:
            return False
        threshold = _float_param(params, "grad_threshold", 5.0)
        return state.grad_norm >= threshold
    if kind == "every_n_steps":
        every = max(1, _int_param(params, "every_n", 4))
        return state.step % every == 0
    if kind == "step_range":
        start = max(1, _int_param(params, "switch_step", 1))
        end = _int_param(params, "end_step", 0)
        return state.step >= start and (end <= 0 or state.step <= end)
    return False


class ConditionTracker:
    """Tracks latching and linear transition ramps for a single conditional node."""

    def __init__(self, params: dict[str, Any], *, latch_key: str = "latch_switch",
                 ramp_key: str = "transition_steps") -> None:
        self.params = dict(params)
        self.latch_key = latch_key
        self.ramp_key = ramp_key
        self.triggered_step: int | None = None
        self.latched: bool = False

    def _uses_latch(self) -> bool:
        kind = str(self.params.get("condition", "step_gte") or "step_gte")
        return kind in _LATCHABLE_CONDITIONS and bool(self.params.get(self.latch_key, True))

    def active(self, state: TrainingState) -> bool:
        """Whether the condition is currently true (respecting latch semantics for metric triggers)."""
        use_latch = self._uses_latch()
        if use_latch and self.latched:
            return True
        matched = eval_condition(self.params, state)
        if matched:
            if self.triggered_step is None:
                self.triggered_step = state.step
            if use_latch:
                self.latched = True
        elif not use_latch:
            self.triggered_step = None
        return matched

    def blend(self, state: TrainingState) -> float:
        """Return a blend factor in [0.0, 1.0]: 0 = branch A/false, 1 = branch B/true."""
        if not self.active(state):
            return 0.0
        ramp = max(0, _int_param(self.params, self.ramp_key, 0))
        if ramp <= 0 or self.triggered_step is None:
            return 1.0
        elapsed = max(0, state.step - self.triggered_step)
        return min(1.0, (elapsed + 1) / ramp)

    def state_dict(self) -> dict[str, Any]:
        return {"triggered_step": self.triggered_step, "latched": self.latched}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        ts = state.get("triggered_step")
        self.triggered_step = int(ts) if ts is not None else None
        self.latched = bool(state.get("latched", False))
