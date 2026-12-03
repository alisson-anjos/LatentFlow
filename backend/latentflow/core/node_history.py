"""Per node training metrics, kept for every run so they can be reviewed after training (and deleted)."""

from __future__ import annotations

import json
import time
from typing import Any, Sequence

from latentflow.core.database import _DB_LOCK, _connect

SCHEMA = """
CREATE TABLE IF NOT EXISTS run_node_metrics (
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    node_id TEXT NOT NULL,
    node_type TEXT NOT NULL,
    label TEXT,
    text TEXT,
    metric TEXT,
    value REAL,
    step_ms REAL,
    details_json TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_node_metrics ON run_node_metrics(run_id, node_id, step);
"""
COLUMNS = ("step", "node_id", "node_type", "label", "text", "metric", "value", "step_ms")


def insert_rows(run_id: str, rows: Sequence[dict[str, Any]]) -> None:
    now = time.time()
    with _DB_LOCK, _connect() as conn:
        conn.executemany(
            f"INSERT INTO run_node_metrics (run_id, {', '.join(COLUMNS)}, details_json, created_at) "
            f"VALUES ({', '.join('?' * (len(COLUMNS) + 3))})",
            [(run_id, *(row[c] for c in COLUMNS), json.dumps(row.get("details") or {}), now) for row in rows],
        )
        conn.commit()


def rows_of(run_id: str, node_id: str | None = None) -> list[dict[str, Any]]:
    query = f"SELECT {', '.join(COLUMNS)}, details_json FROM run_node_metrics WHERE run_id = ?"
    values: list[Any] = [run_id]
    if node_id:
        query, values = query + " AND node_id = ?", [*values, node_id]
    with _DB_LOCK, _connect() as conn:
        found = conn.execute(query + " ORDER BY step, node_id", values).fetchall()
    out = []
    for record in found:
        row = dict(record)
        row["details"] = json.loads(row.pop("details_json") or "{}")
        out.append(row)
    return out


def runs_with_node(tab_id: str, node_id: str, limit: int = 20) -> list[dict[str, Any]]:
    """Newest first: the runs of a workflow tab that recorded this node."""
    with _DB_LOCK, _connect() as conn:
        found = conn.execute(
            """
            SELECT r.run_id, r.workflow_name, r.status, r.created_at FROM runs r
            WHERE r.tab_id = ? AND EXISTS (SELECT 1 FROM run_node_metrics m WHERE m.run_id = r.run_id AND m.node_id = ?)
            ORDER BY r.created_at DESC LIMIT ?
            """,
            (tab_id, node_id, limit),
        ).fetchall()
    return [dict(r) for r in found]


def delete_rows(run_id: str | None = None, tab_id: str | None = None, node_id: str | None = None) -> int:
    """Delete the history of a run, or of a node across a workflow tab. At least a run or a tab is required."""
    if not run_id and not tab_id:
        raise ValueError("Give a run or a workflow tab.")
    clauses, values = [], []
    if run_id:
        clauses.append("run_id = ?")
        values.append(run_id)
    if tab_id:
        clauses.append("run_id IN (SELECT run_id FROM runs WHERE tab_id = ?)")
        values.append(tab_id)
    if node_id:
        clauses.append("node_id = ?")
        values.append(node_id)
    with _DB_LOCK, _connect() as conn:
        cursor = conn.execute(f"DELETE FROM run_node_metrics WHERE {' AND '.join(clauses)}", values)
        conn.commit()
        return cursor.rowcount
