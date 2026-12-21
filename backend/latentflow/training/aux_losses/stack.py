"""Reads the auxiliary losses wired in a graph and evaluates them on every training sample."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from latentflow.core.types import CompiledPlan, GraphNode
from latentflow.training.aux_losses.base import AuxLoss, StepView
from latentflow.training.aux_losses.face import FaceMeshLoss
from latentflow.training.aux_losses.frequency import FrequencyLoss
from latentflow.training.aux_losses.mixer import Mixer, MixerSettings, settings_from
from latentflow.training.aux_losses.perceptual import PerceptualLoss

#: node type -> factory
LOSS_NODES: dict[str, Callable[[GraphNode], AuxLoss]] = {
    "perceptual_loss": lambda node: (FrequencyLoss if str(node.params.get("backbone", "")).startswith("FFT")
                                     else PerceptualLoss)(node),
    "facial_pose_loss": FaceMeshLoss,
}


class AuxStack:
    def __init__(self, losses: list[AuxLoss], settings: MixerSettings,
                 gate_controllers: dict[str, Any] | None = None) -> None:
        self.losses = losses
        self.mixer = Mixer(settings, [loss.node_id for loss in losses])
        self.gate_controllers: dict[str, Any] = gate_controllers or {}
        self.records: dict[str, list[tuple[float, float]]] = {}

    def load(self, device: torch.device, dtype: torch.dtype) -> list[torch.nn.Parameter]:
        """Build the helper networks; returns the parameters the mixer wants trained (if any)."""
        for loss in self.losses:
            loss.load(device, dtype)
        self.mixer.to(device)
        return list(self.mixer.parameters())

    def __call__(self, primary: Tensor, view: StepView, prediction: Tensor) -> Tensor:
        terms = [(loss.node_id, loss.compare(view), loss.weight(view.step, view.total_steps))
                 for loss in self.losses if loss.applies(view)]
        total, weights = self.mixer(primary, terms, view.step, prediction)
        for name, raw, _ in [("primary", primary, 1.0), *terms]:
            self.records.setdefault(name, []).append((float(raw.detach()), weights[name]))
        return total

    def drain(self) -> dict[str, dict[str, float | str]]:
        """Averages of the step for the UI's loss breakdown; losses that did not apply report zero."""
        labels = {"primary": ("Main loss", "#2dd4bf")}
        labels.update({loss.node_id: (loss.label, loss.color) for loss in self.losses})
        out = {}
        for name, (label, color) in labels.items():
            seen = self.records.get(name, [])
            count = max(1, len(seen))
            out[name] = {"label": label, "color": color, "raw": sum(r for r, _ in seen) / count,
                         "weight": sum(w for _, w in seen) / count, "weighted": sum(r * w for r, w in seen) / count}
        self.records = {}
        return out


def wired_losses(plan: CompiledPlan) -> tuple[list[GraphNode], GraphNode | None, dict[str, str]]:
    """Loss nodes whose output reaches the trainer (directly, through a loss_gate, or through a mixer)."""
    found, mixer, ports, _ = _wired_losses_with_gates(plan)
    return found, mixer, ports


def _wired_losses_with_gates(
    plan: CompiledPlan,
) -> tuple[list[GraphNode], GraphNode | None, dict[str, str], dict[str, tuple[GraphNode, str]]]:
    nodes = plan.nodes_by_id
    mixers = {e.source for e in plan.edges
              if nodes.get(e.source) and nodes[e.source].type == "loss_mixer"
              and nodes.get(e.target) and nodes[e.target].type == "trainer_engine"}
    mixer = nodes[sorted(mixers)[0]] if mixers else None
    active_gates: dict[str, str] = {}
    for edge in plan.edges:
        source, target = nodes.get(edge.source), nodes.get(edge.target)
        if not source or not target or source.type != "loss_gate":
            continue
        if mixer and target.id == mixer.id:
            active_gates[source.id] = str(edge.target_handle)
        elif target.type == "trainer_engine":
            active_gates[source.id] = ""
    chosen: dict[str, GraphNode] = {}
    ports: dict[str, str] = {}
    gated: dict[str, tuple[GraphNode, str]] = {}
    for edge in plan.edges:
        source, target = nodes.get(edge.source), nodes.get(edge.target)
        if not source or not target or source.type not in LOSS_NODES:
            continue
        if mixer and target.id == mixer.id:
            chosen[source.id], ports[source.id] = source, str(edge.target_handle)
        elif target.type == "trainer_engine":
            chosen[source.id] = source
        elif target.id in active_gates:
            chosen[source.id] = source
            gated[source.id] = (target, str(edge.target_handle or "loss_true"))
            if active_gates[target.id]:
                ports[source.id] = active_gates[target.id]
    return list(chosen.values()), mixer, ports, gated


def build_aux_stack(plan: CompiledPlan, state_box: list[Any] | None = None) -> AuxStack | None:
    found, mixer, ports, gated = _wired_losses_with_gates(plan)
    if not found and mixer is None:
        return None
    settings = settings_from(mixer.params, ports) if mixer else MixerSettings()
    controllers: dict[str, Any] = {}
    losses: list[AuxLoss] = []
    if gated:
        from latentflow.training.control_flow import GatedAuxLoss, LossGateController

        for node in found:
            inner = LOSS_NODES[node.type](node)
            if node.id in gated:
                gate_node, branch = gated[node.id]
                ctrl = controllers.setdefault(gate_node.id, LossGateController(gate_node))
                losses.append(GatedAuxLoss(inner, ctrl, branch, state_box if state_box is not None else []))
            else:
                losses.append(inner)
    else:
        losses = [LOSS_NODES[node.type](node) for node in found]
    return AuxStack(losses, settings, gate_controllers=controllers)
