"""What a running graph tells the UI: the node that starts, the progress inside it and its events."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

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
        await self.broadcast({**self._envelope(), **payload})

    async def _cards(self, done: int, total: int) -> None:
        await self.broadcast({
            "type": "step_metrics", "step": done, "max_steps": total, "no_loss": True, "loss": 0.0, "grad_norm": 0.0,
            "lr": 0.0, "psnr": 0.0, "vram_mb": 0, "step_ms": 0.0, "per_node": dict(self.cards), **self._envelope(),
        })
