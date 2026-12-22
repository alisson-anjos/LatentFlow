"""What a run is doing right now, kept so that a page opened or reloaded mid run shows the same thing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_FINISHED = ("run_completed", "run_stopped", "run_error")


@dataclass
class LiveState:
    phase: dict[str, Any] | None = None  # the loading / downloading / caching bar
    failure: dict[str, str] | None = None
    node: str | None = None  # the node working now
    cards: dict[str, Any] = field(default_factory=dict)  # latest content of the node cards

    def observe(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "phase_progress":
            self.phase = ({k: event.get(k) for k in ("phase", "label", "percent", "detail")}
                          if event.get("phase") else None)
        elif kind == "node_pulse":
            self.node = event.get("node_id")
        elif kind == "step_metrics":
            if not event.get("no_loss"):
                self.phase = None
            if event.get("per_node"):  # progress reports carry only the working nodes
                self.cards = {**self.cards, **event["per_node"]} if event.get("no_loss") else dict(event["per_node"])
        elif kind in _FINISHED:
            self.phase, self.node = None, None
            self.failure = ({"node_id": event["node_id"], "message": event.get("message", "")}
                            if kind == "run_error" and event.get("node_id") else None)

    def snapshot(self) -> dict[str, Any]:
        return {"failed_node": self.failure, "phase_progress": self.phase, "pulsing_node_id": self.node, "per_node": self.cards}
