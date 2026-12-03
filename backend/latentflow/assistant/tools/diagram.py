"""Drawing a workflow with PIL: boxes where the nodes are, wires between them, problems outlined."""

from __future__ import annotations

import base64
import io
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from latentflow.core.registry import NodeRegistry

WIDE, TALL, MARGIN, LARGEST = 300, 130, 40, 1800
_COLOURS = {"error": (244, 63, 94), "warning": (245, 158, 11)}


def _positions(nodes: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    spots = {n["id"]: (float((n.get("position") or {}).get("x", 0)), float((n.get("position") or {}).get("y", 0))) for n in nodes}
    if len(set(spots.values())) < len(spots):  # stacked or missing positions: lay them out by the wires
        spots = {i: (index % 4 * (WIDE + 60), index // 4 * (TALL + 60)) for index, i in enumerate(spots)}
    left, top = min(x for x, _ in spots.values()), min(y for _, y in spots.values())
    return {i: (x - left + MARGIN, y - top + MARGIN) for i, (x, y) in spots.items()}


def draw(graph: dict[str, Any], marked: dict[str, str]) -> str:
    titles = {s.type: s.title for s in NodeRegistry.list_specs()}
    spots = _positions(graph["nodes"])
    width = int(max(x for x, _ in spots.values()) + WIDE + MARGIN)
    height = int(max(y for _, y in spots.values()) + TALL + MARGIN)
    image = Image.new("RGB", (width, height), (10, 13, 20))
    canvas = ImageDraw.Draw(image)
    big, small = ImageFont.load_default(size=17), ImageFont.load_default(size=13)
    for edge in graph["edges"]:
        if edge["source"] in spots and edge["target"] in spots:
            (sx, sy), (tx, ty) = spots[edge["source"]], spots[edge["target"]]
            start, end = (sx + WIDE, sy + TALL / 2), (tx, ty + TALL / 2)
            middle = (start[0] + end[0]) / 2
            canvas.line([start, (middle, start[1]), (middle, end[1]), end], fill=(99, 102, 241), width=2)
            canvas.ellipse([end[0] - 4, end[1] - 4, end[0] + 4, end[1] + 4], fill=(129, 140, 248))
    for node in graph["nodes"]:
        x, y = spots[node["id"]]
        level = marked.get(node["id"])
        canvas.rounded_rectangle([x, y, x + WIDE, y + TALL], radius=12, fill=(23, 28, 41), outline=_COLOURS.get(level, (71, 85, 105)),
                                 width=4 if level else 1)
        canvas.text((x + 12, y + 8), str(titles.get(node["type"], node["type"]))[:32], font=big, fill=(241, 245, 249))
        canvas.text((x + 12, y + 32), f"{node['id']}{'  (bypassed)' if node.get('bypassed') else ''}", font=small, fill=(100, 116, 139))
        for line, (key, value) in enumerate([p for p in node["params"].items() if p[1] not in ("", None)][:4]):
            canvas.text((x + 12, y + 52 + line * 18), f"{key}: {value}"[:42], font=small, fill=(148, 163, 184))
    image.thumbnail((LARGEST, LARGEST))
    buffer = io.BytesIO()
    image.save(buffer, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
