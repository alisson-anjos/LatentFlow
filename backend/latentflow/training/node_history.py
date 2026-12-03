"""Records what every node measured at each step: in the database for the UI, and as a file next to the weights."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from latentflow.core.node_history import insert_rows
from latentflow.core.types import CompiledPlan

#: artifact written into the run's output folder, one JSON object per node and step
FILE_NAME = "node_metrics.jsonl"


def rows_from_cards(plan: CompiledPlan, step: int, cards: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The measured values of the live node cards, without pictures."""
    rows = []
    for node_id, card in cards.items():
        details = {k: v for k, v in (card.get("details") or {}).items() if k != "gallery"}
        rows.append({
            "step": step, "node_id": node_id, "node_type": plan.nodes_by_id[node_id].type,
            "label": card.get("primary_label"), "text": str(card.get("primary_value", "")),
            "metric": card.get("chart_key"), "value": card.get("chart_value"), "step_ms": card.get("step_ms"),
            "details": details,
        })
    return rows


class NodeHistory:
    def __init__(self, plan: CompiledPlan, run_id: str, output_dir: Path) -> None:
        self.plan, self.run_id = plan, run_id
        self.path = output_dir / FILE_NAME

    def record(self, step: int, cards: dict[str, dict[str, Any]]) -> None:
        rows = rows_from_cards(self.plan, step, cards)
        if not rows:
            return
        insert_rows(self.run_id, rows)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
