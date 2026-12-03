"""Universal DAG pulse wave emitter for real-time node/edge flow animation.

Works automatically for ANY workflow graph and ANY registered model plugin by
walking `plan.execution_order` asynchronously with 0 ms GPU blocking overhead.
"""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

from latentflow.core.types import CompiledPlan


class DagPulseController:
    """Fires non-blocking topological pulse waves across all active nodes in a graph."""

    def __init__(
        self,
        plan: CompiledPlan,
        session: Any,
        broadcast: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        self._plan = plan
        self._session = session
        self._broadcast = broadcast
        self._task: asyncio.Task[Any] | None = None

    async def pulse_node(self, node_id: str | None, step: int) -> None:
        if not node_id:
            return
        await self._broadcast(
            {
                "type": "node_pulse",
                "tab_id": self._session.tab_id,
                "run_id": self._session.run_id,
                "node_id": node_id,
                "step": step,
            }
        )

    def start_wave(self, node_ids: list[str] | None, step: int, interval: float = 0.12) -> None:
        """Start a non-blocking wave over `node_ids` (or full `plan.execution_order` if None)."""
        if self._task is not None and not self._task.done():
            self._task.cancel()
        seq = [nid for nid in (node_ids if node_ids is not None else self._plan.execution_order) if nid]
        if not seq:
            return

        async def _run() -> None:
            try:
                for nid in seq:
                    if self._session.stop_event.is_set():
                        break
                    await self.pulse_node(nid, step)
                    await asyncio.sleep(interval)
            except asyncio.CancelledError:
                pass

        self._task = asyncio.create_task(_run())

    def stop(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
