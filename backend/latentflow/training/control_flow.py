"""Runtime implementations of LatentFlow's training control-flow nodes.

Every router/gate/guard returns ``None`` from ``from_plan(...)`` when its node is
not wired into the graph, guaranteeing 0 ms overhead for workflows that do not use it.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import Tensor

from latentflow.core.types import CompiledPlan, GraphNode
from latentflow.engine.data_pipeline import Item
from latentflow.core.loss_parser import compile_loss_expression
from latentflow.training.aux_losses.base import AuxLoss, StepView
from latentflow.training.conditions import ConditionTracker, TrainingState


def _linked_ids(plan: CompiledPlan) -> set[str]:
    return {e.source for e in plan.edges} | {e.target for e in plan.edges}


def apply_noise_offset(noise: Tensor, offset: float) -> Tensor:
    """Channel-wise noise offset compatible with 3D audio, 4D image, and 5D video latents."""
    if offset <= 0.0 or noise.ndim < 2:
        return noise
    shape = (noise.shape[0], noise.shape[1], *([1] * (noise.ndim - 2)))
    return noise + offset * torch.randn(shape, device=noise.device, dtype=noise.dtype)


# ---------------------------------------------------------------------------
# 1. Dataset Switch (If / Curriculum Router)
# ---------------------------------------------------------------------------

class DatasetRouter:
    """Routes training batch draws between Dataset A and Dataset B dynamically."""

    def __init__(self, node: GraphNode, pool_a: list[int], pool_b: list[int],
                 rng: random.Random | None = None) -> None:
        self.node_id = node.id
        self.params = dict(node.params)
        self.mode = str(self.params.get("mode", "switch_at_condition") or "switch_at_condition")
        self.tracker = ConditionTracker(self.params, latch_key="latch_switch", ramp_key="transition_steps")
        self._all_a = list(pool_a)
        self._all_b = list(pool_b)
        self.pool_a = list(pool_a)
        self.pool_b = list(pool_b)
        self._order_a: list[int] = []
        self._order_b: list[int] = []
        self._rng = rng or random.Random()
        self._last_branch: str | None = None
        self.last_ratio_b: float = 0.0
        self.last_label: str = "A (100%)"

    @classmethod
    def from_plan(cls, plan: CompiledPlan, items: list[Item]) -> "DatasetRouter | None":
        linked = _linked_ids(plan)
        node = next((n for nid, n in plan.nodes_by_id.items() if n.type == "dataset_switch" and nid in linked), None)
        if node is None:
            return None
        tag_a, tag_b = f"{node.id}:A", f"{node.id}:B"
        pool_a = [i for i, item in enumerate(items) if item.stream_tag == tag_a]
        pool_b = [i for i, item in enumerate(items) if item.stream_tag == tag_b]
        if not pool_a and not pool_b:
            return None
        return cls(node, pool_a, pool_b)

    def sync_exclusions(self, infos: list[Any], exclusions: set[str]) -> None:
        """Keep both A and B pools aligned with live sample exclusions."""
        self.pool_a = [i for i in self._all_a if infos[i].path not in exclusions]
        self.pool_b = [i for i in self._all_b if infos[i].path not in exclusions]
        self._order_a.clear()
        self._order_b.clear()
        if not self.pool_a and not self.pool_b:
            raise RuntimeError("All training targets in Dataset Switch (A and B) are excluded. Restore at least one target.")

    def ratio_b(self, state: TrainingState) -> float:
        """Probability / ratio in [0.0, 1.0] of drawing from Dataset B at ``state``."""
        if not self.pool_b:
            return 0.0
        if not self.pool_a:
            return 1.0
        if self.mode == "switch_at_condition":
            return 1.0 if self.tracker.active(state) else 0.0
        if self.mode == "crossfade_a_to_b":
            return self.tracker.blend(state)
        if self.mode == "alternate_steps":
            sa = max(1, int(self.params.get("steps_a", 4) or 1))
            sb = max(1, int(self.params.get("steps_b", 1) or 1))
            pos = (max(1, state.step) - 1) % (sa + sb)
            return 0.0 if pos < sa else 1.0
        if self.mode == "weighted_mix":
            return max(0.0, min(1.0, float(self.params.get("prob_b", 0.5) or 0.0)))
        return 0.0

    def _draw_from(self, pool: list[int], order: list[int]) -> int:
        if not order:
            order.extend(self._rng.sample(pool, len(pool)))
        return order.pop()

    def draw_batch(self, batch_size: int, state: TrainingState) -> tuple[list[int], str | None]:
        """Draw ``batch_size`` sample indices and return an optional transition log message."""
        p_b = self.ratio_b(state)
        self.last_ratio_b = p_b
        branch = "B" if p_b >= 1.0 else ("A" if p_b <= 0.0 else f"Mix {int(round(p_b * 100))}% B")
        self.last_label = f"{branch} (100%)" if branch in ("A", "B") else branch
        notice: str | None = None
        if self._last_branch is not None and branch != self._last_branch and (branch in ("A", "B") or self._last_branch in ("A", "B")):
            notice = f"[Dataset Switch] step {state.step}: routed {self._last_branch} -> {branch}"
        self._last_branch = branch

        batch: list[int] = []
        for _ in range(batch_size):
            use_b = (p_b >= 1.0) or (p_b > 0.0 and self._rng.random() < p_b)
            if use_b and self.pool_b:
                batch.append(self._draw_from(self.pool_b, self._order_b))
            else:
                batch.append(self._draw_from(self.pool_a, self._order_a))
        return batch, notice

    def active_pool(self, state: TrainingState) -> list[int]:
        """Eligible pool for multi-GPU data-parallel sampling at ``state``."""
        p_b = self.ratio_b(state)
        self.last_ratio_b = p_b
        if p_b >= 1.0 and self.pool_b:
            self.last_label = "B (100%)"
            return self.pool_b
        if p_b <= 0.0 and self.pool_a:
            self.last_label = "A (100%)"
            return self.pool_a
        self.last_label = f"Mix {int(round(p_b * 100))}% B"
        return self.pool_b if self._rng.random() < p_b else self.pool_a

    def card_info(self) -> dict[str, Any]:
        return {
            "primary_label": "Active stream",
            "primary_value": self.last_label,
            "chart_key": "ratio_b",
            "chart_value": round(self.last_ratio_b, 3),
            "details": {
                "mode": self.mode,
                "dataset_a": len(self.pool_a),
                "dataset_b": len(self.pool_b),
                "ratio_b": f"{self.last_ratio_b:.0%}",
            },
        }


# ---------------------------------------------------------------------------
# 2. Noise Curriculum Switch (If)
# ---------------------------------------------------------------------------

class NoiseScheduleRouter:
    """Dynamically switches or blends two ``noise_scheduler`` configs during training."""

    def __init__(self, node: GraphNode, schedule_a: dict[str, Any], schedule_b: dict[str, Any],
                 rng: random.Random | None = None) -> None:
        self.node_id = node.id
        self.params = dict(node.params)
        self.schedule_a = dict(schedule_a)
        self.schedule_b = dict(schedule_b)
        self.tracker = ConditionTracker(self.params, latch_key="latch_switch", ramp_key="transition_steps")
        self._rng = rng or random.Random()
        self._last_branch: str | None = None
        self.last_blend: float = 0.0
        self.last_label: str = "Schedule A"

    @classmethod
    def from_plan(cls, plan: CompiledPlan) -> "NoiseScheduleRouter | None":
        nodes = plan.nodes_by_id
        wired_switch = next(
            (nodes[e.source] for e in plan.edges
             if nodes.get(e.source) and nodes[e.source].type == "noise_schedule_switch"
             and nodes.get(e.target) and nodes[e.target].type == "trainer_engine"),
            None,
        )
        if wired_switch is None:
            return None
        sched_a: dict[str, Any] = {}
        sched_b: dict[str, Any] = {}
        for edge in plan.edges:
            if edge.target != wired_switch.id:
                continue
            src = nodes.get(edge.source)
            if src is None:
                continue
            if str(edge.target_handle) == "schedule_a":
                sched_a = dict(src.params)
            elif str(edge.target_handle) == "schedule_b":
                sched_b = dict(src.params)
        if not sched_a and not sched_b:
            return None
        return cls(wired_switch, sched_a or sched_b, sched_b or sched_a)

    def resolve(self, state: TrainingState) -> tuple[dict[str, Any], str | None]:
        """Return the active noise schedule dict for this step and an optional log message."""
        blend = self.tracker.blend(state)
        self.last_blend = blend
        branch = "Schedule B" if blend >= 1.0 else ("Schedule A" if blend <= 0.0 else f"Blend {int(round(blend * 100))}% B")
        self.last_label = branch
        notice: str | None = None
        if self._last_branch is not None and branch != self._last_branch and (
            branch in ("Schedule A", "Schedule B") or self._last_branch in ("Schedule A", "Schedule B")
        ):
            notice = f"[Noise Switch] step {state.step}: {self._last_branch} -> {branch}"
        self._last_branch = branch
        use_b = (blend >= 1.0) or (blend > 0.0 and self._rng.random() < blend)
        return (self.schedule_b if use_b else self.schedule_a), notice

    def card_info(self) -> dict[str, Any]:
        return {
            "primary_label": "Noise curriculum",
            "primary_value": self.last_label,
            "chart_key": "blend",
            "chart_value": round(self.last_blend, 3),
            "details": {
                "schedule_a": str(self.schedule_a.get("distribution", "uniform")),
                "schedule_b": str(self.schedule_b.get("distribution", "uniform")),
                "blend_b": f"{self.last_blend:.0%}",
            },
        }


# ---------------------------------------------------------------------------
# 3. Conditional Loss Gate (If) — Aux Wrapper & Primary Loss Switch
# ---------------------------------------------------------------------------

class LossGateController:
    """Computes effective gate weights (true/false) for a ``loss_gate`` node."""

    def __init__(self, node: GraphNode) -> None:
        self.node_id = node.id
        self.params = dict(node.params)
        self.tracker = ConditionTracker(self.params, latch_key="latch", ramp_key="ramp_steps")
        self.weight_true = float(self.params.get("weight_true", 1.0) if self.params.get("weight_true") is not None else 1.0)
        self.weight_false = float(self.params.get("weight_false", 0.0) if self.params.get("weight_false") is not None else 0.0)
        self.last_blend: float = 0.0
        self.last_multiplier: float = self.weight_false

    def evaluate(self, state: TrainingState) -> tuple[float, float]:
        """Return ``(effective_true_weight, effective_false_weight)`` at ``state``."""
        blend = self.tracker.blend(state)
        self.last_blend = blend
        w_true = self.weight_true * blend
        w_false = self.weight_false * (1.0 - blend)
        self.last_multiplier = w_true + w_false
        return w_true, w_false

    def card_info(self) -> dict[str, Any]:
        if self.last_blend >= 1.0:
            label = f"OPEN ({self.weight_true:.2f}x)"
        elif self.last_blend <= 0.0:
            label = f"CLOSED ({self.weight_false:.2f}x)" if self.weight_false > 0 else "CLOSED (0.00x)"
        else:
            label = f"RAMP ({self.last_blend:.0%})"
        return {
            "primary_label": "Loss gate",
            "primary_value": label,
            "chart_key": "gate_blend",
            "chart_value": round(self.last_blend, 3),
            "details": {
                "condition": str(self.params.get("condition", "ema_loss_lte")),
                "weight_true": self.weight_true,
                "weight_false": self.weight_false,
            },
        }


class GatedAuxLoss(AuxLoss):
    """Wraps an ``AuxLoss`` behind a ``loss_gate`` so gated-off steps skip GPU work completely."""

    def __init__(self, inner: AuxLoss, controller: LossGateController, branch: str,
                 state_box: list[TrainingState]) -> None:
        self.inner = inner
        self.controller = controller
        self.branch = branch  # "loss_true" or "loss_false"
        self.state_box = state_box
        self.node_id = inner.node_id
        self.params = inner.params
        self.label = inner.label
        self.color = inner.color

    def _gate_scale(self, step: int, total: int) -> float:
        state = self.state_box[0] if self.state_box else TrainingState(step=step, max_steps=total)
        w_true, w_false = self.controller.evaluate(state)
        return w_true if self.branch == "loss_true" else w_false

    def weight(self, step: int, total: int) -> float:
        return self.inner.weight(step, total) * self._gate_scale(step, total)

    def applies(self, view: StepView) -> bool:
        if self._gate_scale(view.step, view.total_steps) <= 0.0:
            return False
        return self.inner.applies(view)

    def load(self, device: torch.device, dtype: torch.dtype) -> None:
        self.inner.load(device, dtype)

    def compare(self, view: StepView) -> Tensor:
        return self.inner.compare(view)


class PrimaryLossGate:
    """Handles ``custom_loss`` -> ``loss_gate`` -> ``trainer_engine`` dynamic primary loss switching."""

    def __init__(self, node: GraphNode, fn_true: Callable[..., Tensor], fn_false: Callable[..., Tensor] | None) -> None:
        self.node_id = node.id
        self.controller = LossGateController(node)
        self.fn_true = fn_true
        self.fn_false = fn_false

    @classmethod
    def from_plan(cls, plan: CompiledPlan) -> "PrimaryLossGate | None":
        nodes = plan.nodes_by_id
        gate = next(
            (nodes[e.source] for e in plan.edges
             if nodes.get(e.source) and nodes[e.source].type == "loss_gate"
             and nodes.get(e.target) and nodes[e.target].type in ("trainer_engine", "loss_mixer", "masked_loss")),
            None,
        )
        if gate is None:
            return None
        true_node: GraphNode | None = None
        false_node: GraphNode | None = None
        for edge in plan.edges:
            if edge.target != gate.id:
                continue
            src = nodes.get(edge.source)
            if src is None or src.type != "custom_loss":
                continue
            if str(edge.target_handle) == "loss_true":
                true_node = src
            elif str(edge.target_handle) == "loss_false":
                false_node = src
        if true_node is None:
            return None
        fn_true = compile_loss_expression(str(true_node.params.get("formula", "mse(pred, target)")), backend="torch")
        fn_false = (
            compile_loss_expression(str(false_node.params.get("formula", "mse(pred, target)")), backend="torch")
            if false_node is not None else None
        )
        return cls(gate, fn_true, fn_false)

    def __call__(self, state: TrainingState, **kwargs: Any) -> Tensor:
        w_true, w_false = self.controller.evaluate(state)
        parts: list[Tensor] = []
        if w_true > 0.0:
            parts.append(self.fn_true(**kwargs) * w_true)
        if w_false > 0.0 and self.fn_false is not None:
            parts.append(self.fn_false(**kwargs) * w_false)
        if not parts:
            return self.fn_true(**kwargs) * 0.0
        out = parts[0]
        for extra in parts[1:]:
            out = out + extra
        return out

    def card_info(self) -> dict[str, Any]:
        return self.controller.card_info()


# ---------------------------------------------------------------------------
# 4. Training Guard (Early Stop / Best Checkpoint / LR Plateau / Spike Shield)
# ---------------------------------------------------------------------------

@dataclass
class GuardAction:
    save_best: bool = False
    early_stop: bool = False
    lr_scale_changed: bool = False
    lr_scale: float = 1.0
    notices: tuple[str, ...] = ()


class TrainingGuard:
    """Closed-loop training guard driven by EMA loss and gradient norm."""

    def __init__(self, node: GraphNode) -> None:
        self.node_id = node.id
        self.params = dict(node.params)
        self.ema_alpha = max(0.01, min(0.5, float(self.params.get("ema_alpha", 0.1) or 0.1)))
        self.min_steps = max(0, int(self.params.get("min_steps", 50) or 0))
        self.save_best = bool(self.params.get("save_best_checkpoint", True))
        self.best_cooldown = max(1, int(self.params.get("best_cooldown_steps", 25) or 1))
        self.early_stop_enabled = bool(self.params.get("early_stop_on_plateau", False))
        self.patience = max(1, int(self.params.get("patience_steps", 150) or 1))
        self.min_delta = max(0.0, float(self.params.get("min_delta", 0.001) or 0.0))
        self.reduce_lr_enabled = bool(self.params.get("reduce_lr_on_plateau", False))
        self.lr_patience = max(1, int(self.params.get("lr_patience", 80) or 1))
        self.lr_decay_factor = max(0.05, min(0.95, float(self.params.get("lr_decay_factor", 0.5) or 0.5)))
        self.skip_spike = bool(self.params.get("skip_grad_spike", True))
        self.max_grad_spike = max(0.1, float(self.params.get("max_grad_spike", 10.0) or 10.0))

        self.ema_loss: float | None = None
        self.best_ema: float | None = None
        self.best_step: int = 0
        self.last_best_saved_step: int = -10**9
        self.steps_since_improvement: int = 0
        self.lr_steps_since_improvement: int = 0
        self.lr_scale: float = 1.0
        self.skipped_steps: int = 0

    @classmethod
    def from_plan(cls, plan: CompiledPlan) -> "TrainingGuard | None":
        linked = _linked_ids(plan)
        node = next((n for nid, n in plan.nodes_by_id.items() if n.type == "training_guard" and nid in linked), None)
        return cls(node) if node is not None else None

    def should_skip_step(self, grad_norm: float) -> bool:
        """Called after gradient clipping and before ``optimizer.step()``."""
        if not self.skip_spike:
            return False
        if grad_norm > self.max_grad_spike:
            self.skipped_steps += 1
            return True
        return False

    def observe(self, step: int, loss: float, grad_norm: float) -> GuardAction:
        """Update EMA loss and decide whether to save best, reduce LR, or early-stop."""
        self.ema_loss = loss if self.ema_loss is None else (self.ema_alpha * loss + (1.0 - self.ema_alpha) * self.ema_loss)
        notices: list[str] = []
        save_best = False
        early_stop = False
        lr_scale_changed = False

        improved = self.best_ema is None or (self.best_ema - self.ema_loss) > self.min_delta
        strict_new_best = self.best_ema is None or self.ema_loss < self.best_ema

        if strict_new_best:
            self.best_ema = self.ema_loss
            self.best_step = step
            if self.save_best and step >= self.min_steps and (step - self.last_best_saved_step) >= self.best_cooldown:
                save_best = True
                self.last_best_saved_step = step
                notices.append(f"[Training Guard] step {step}: new best EMA loss {self.best_ema:.5f} -> saving _best checkpoint")

        if improved:
            self.steps_since_improvement = 0
            self.lr_steps_since_improvement = 0
        elif step >= self.min_steps:
            self.steps_since_improvement += 1
            self.lr_steps_since_improvement += 1

        if self.reduce_lr_enabled and step >= self.min_steps and self.lr_steps_since_improvement >= self.lr_patience:
            self.lr_scale = max(1e-4, self.lr_scale * self.lr_decay_factor)
            self.lr_steps_since_improvement = 0
            lr_scale_changed = True
            notices.append(f"[Training Guard] step {step}: EMA plateau -> reducing LR multiplier to {self.lr_scale:.3f}x")

        if self.early_stop_enabled and step >= self.min_steps and self.steps_since_improvement >= self.patience:
            early_stop = True
            notices.append(
                f"[Training Guard] step {step}: early stop triggered (no EMA improvement > {self.min_delta:g} for {self.patience} steps)"
            )

        return GuardAction(
            save_best=save_best,
            early_stop=early_stop,
            lr_scale_changed=lr_scale_changed,
            lr_scale=self.lr_scale,
            notices=tuple(notices),
        )

    def card_info(self) -> dict[str, Any]:
        ema = f"{self.ema_loss:.4f}" if self.ema_loss is not None else "—"
        best = f"{self.best_ema:.4f}" if self.best_ema is not None else "—"
        return {
            "primary_label": "EMA / Best",
            "primary_value": f"{ema} / {best}",
            "chart_key": "ema_loss",
            "chart_value": round(self.ema_loss or 0.0, 5),
            "details": {
                "best_step": self.best_step,
                "patience": f"{self.steps_since_improvement}/{self.patience}" if self.early_stop_enabled else "off",
                "lr_scale": f"{self.lr_scale:.3f}x",
                "skipped_spikes": self.skipped_steps,
            },
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "ema_loss": self.ema_loss,
            "best_ema": self.best_ema,
            "best_step": self.best_step,
            "last_best_saved_step": self.last_best_saved_step,
            "steps_since_improvement": self.steps_since_improvement,
            "lr_steps_since_improvement": self.lr_steps_since_improvement,
            "lr_scale": self.lr_scale,
            "skipped_steps": self.skipped_steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        self.ema_loss = state.get("ema_loss")
        self.best_ema = state.get("best_ema")
        self.best_step = int(state.get("best_step", 0) or 0)
        self.last_best_saved_step = int(state.get("last_best_saved_step", -10**9))
        self.steps_since_improvement = int(state.get("steps_since_improvement", 0) or 0)
        self.lr_steps_since_improvement = int(state.get("lr_steps_since_improvement", 0) or 0)
        self.lr_scale = float(state.get("lr_scale", 1.0) or 1.0)
        self.skipped_steps = int(state.get("skipped_steps", 0) or 0)
