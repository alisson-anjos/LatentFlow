"""What a running graph tells the UI: the node that starts, the progress inside it and its events."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from latentflow.core.database import db_insert_metric, db_update_run_progress

Broadcast = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass
class LiveGraph:
    """Callbacks for one run; ``cards`` keeps the latest progress of every node."""

    session: Any
    broadcast: Broadcast
    on_count: Callable[[int, int], None] | None = None

    def __post_init__(self) -> None:
        self.cards: dict[str, dict[str, Any]] = {}

    def _envelope(self) -> dict[str, Any]:
        return {"tab_id": self.session.tab_id, "run_id": self.session.run_id}

    async def node_started(self, node_id: str) -> None:
        await self.broadcast({"type": "node_pulse", "node_id": node_id, "step": 1, **self._envelope()})

    async def progress(self, node_id: str, done: int, total: int, preview: str | None) -> None:
        self.cards[node_id] = {"primary_label": "Processing", "primary_value": f"{done}/{total}",
                               **({"preview_image": preview} if preview else {})}
        if self.on_count:
            self.on_count(done, total)
        await self.node_started(node_id)  # keeps the node and its wires moving while it works
        await self._cards(done, total)

    async def finished(self, results: dict[str, Any]) -> None:
        """Show what every node of a finished pass produced."""
        self.cards.update({node_id: result.snapshot() for node_id, result in results.items()})
        await self._cards(1, 1)

    async def event(self, payload: dict[str, Any]) -> None:
        ev = {**self._envelope(), **payload}
        kind = ev.get("type")
        if kind == "step_metrics" and not ev.get("no_loss"):
            if isinstance(ev.get("per_node"), dict):
                self.cards.update(ev["per_node"])
            ev["per_node"] = dict(self.cards)
            if self.session.metrics:
                self.session.metrics[-1] = {**self.session.metrics[-1], "per_node": {}}
            self.session.metrics = (self.session.metrics + [ev])[-200:]
            try:
                db_insert_metric(
                    self.session.run_id,
                    step=int(ev.get("step", 0)),
                    loss=float(ev.get("loss", 0.0)),
                    grad_norm=float(ev.get("grad_norm", 0.0)),
                    lr=float(ev.get("lr", 0.0)),
                    psnr=float(ev.get("psnr", 0.0)),
                    vram_mb=int(ev.get("vram_mb", 0)),
                    step_ms=float(ev.get("step_ms", 0.0)),
                    block_grads=ev.get("block_grads"),
                    sample_name=ev.get("sample_name"),
                    sample_path=ev.get("sample_path"),
                    step_samples=ev.get("step_samples"),
                    gpu_temp=ev.get("gpu_temp"),
                    gpu_power=ev.get("gpu_power"),
                    loss_breakdown=ev.get("loss_breakdown"),
                )
                db_update_run_progress(
                    self.session.run_id,
                    current_step=int(ev.get("step", 0)),
                    max_steps=int(ev.get("max_steps", 0)),
                    loss=float(ev.get("loss", 0.0)),
                    psnr=float(ev.get("psnr", 0.0)),
                    backend_engine=str(ev.get("backend_engine") or "Model Architect (from-scratch)"),
                )
            except Exception:
                pass
        elif kind == "sample_preview":
            sample_item = {k: v for k, v in ev.items() if k not in ("type", "tab_id", "run_id")}
            self.session.samples = (self.session.samples + [sample_item])[-16:]
        await self.broadcast(ev)

    async def _cards(self, done: int, total: int) -> None:
        await self.broadcast({
            "type": "step_metrics", "step": done, "max_steps": total, "no_loss": True, "loss": 0.0, "grad_norm": 0.0,
            "lr": 0.0, "psnr": 0.0, "vram_mb": 0, "step_ms": 0.0, "per_node": dict(self.cards), **self._envelope(),
        })
