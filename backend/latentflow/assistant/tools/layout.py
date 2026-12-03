"""Placing nodes in columns that follow the wires, so a workflow reads from left to right."""

from __future__ import annotations

from typing import Any

COLUMN, ROW = 380, 300


def arrange(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ids = [n["id"] for n in nodes]
    depth = {i: 0 for i in ids}
    links = [(e["source"], e["target"]) for e in edges if e.get("source") in depth and e.get("target") in depth]
    for _ in range(len(ids)):  # longest path from a source; bounded, so a cycle cannot loop forever
        for source, target in links:
            depth[target] = max(depth[target], min(depth[source] + 1, len(ids)))
    # a node that only feeds one far column sits next to it instead of at the left edge
    for node in ids:
        targets = [depth[t] for s, t in links if s == node]
        if targets and not any(t == node for _, t in links):
            depth[node] = max(0, min(targets) - 1)
    filled: dict[int, int] = {}
    placed = []
    for node in nodes:
        column = depth[node["id"]]
        row = filled.get(column, 0)
        filled[column] = row + 1
        placed.append({**node, "position": {"x": 60 + column * COLUMN, "y": 80 + row * ROW}})
    return placed
