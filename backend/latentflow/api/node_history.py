"""Reviewing, downloading and deleting the per node history of training runs."""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from latentflow.core.node_history import COLUMNS, delete_rows, rows_of, runs_with_node

router = APIRouter(prefix="/api/node-history", tags=["node history"])
_POINTS = 300


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [r["value"] for r in rows if r["value"] is not None]
    stride = max(1, len(rows) // _POINTS)
    sampled = rows[::stride]
    if rows and sampled[-1] is not rows[-1]:
        sampled.append(rows[-1])
    out: dict[str, Any] = {
        "steps": len(rows), "label": rows[-1]["label"] if rows else None, "metric": rows[-1]["metric"] if rows else None,
        "last_text": rows[-1]["text"] if rows else None, "details": rows[-1]["details"] if rows else {},
        "points": [[r["step"], r["value"]] for r in sampled if r["value"] is not None],
        "mean_step_ms": round(sum(r["step_ms"] or 0 for r in rows) / len(rows), 1) if rows else 0,
    }
    if values:
        out.update(first=values[0], last=values[-1], min=min(values), max=max(values), mean=sum(values) / len(values))
    return out


@router.get("")
def node_history(tab_id: str, node_id: str) -> dict[str, Any]:
    return {"runs": [{**run, **summarize(rows_of(run["run_id"], node_id))} for run in runs_with_node(tab_id, node_id)]}


@router.get("/export")
def export(run_id: str, node_id: str | None = None, format: str = "csv") -> Response:
    rows = rows_of(run_id, node_id)
    if not rows:
        raise HTTPException(status_code=404, detail="No node history recorded for this run.")
    if format == "jsonl":
        body, media = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "application/x-ndjson"
    elif format == "csv":
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow([*COLUMNS, "details"])
        writer.writerows([*(r[c] for c in COLUMNS), json.dumps(r["details"], ensure_ascii=False)] for r in rows)
        body, media = buffer.getvalue(), "text/csv"
    else:
        raise HTTPException(status_code=422, detail="format must be csv or jsonl")
    name = re.sub(r"[^\w.-]", "_", f"node_metrics_{run_id}{'_' + node_id if node_id else ''}.{format}")
    return Response(content=body, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.delete("")
def delete(run_id: str | None = None, tab_id: str | None = None, node_id: str | None = None) -> dict[str, int]:
    if not run_id and not tab_id:
        raise HTTPException(status_code=422, detail="Give run_id or tab_id.")
    return {"deleted": delete_rows(run_id, tab_id, node_id)}
