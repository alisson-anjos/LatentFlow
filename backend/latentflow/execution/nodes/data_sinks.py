"""Nodes that consume or observe streams: export, probe, reroute."""

from __future__ import annotations

import json
from typing import Any

from latentflow.core.types import GraphNode
from latentflow.engine.data_pipeline import Item
from latentflow.engine.dataset_forge import export_forged_item
from latentflow.engine.dataset_stream import IMAGE_EXTS, VIDEO_EXTS
from latentflow.execution.gallery import build_gallery
from latentflow.execution.core import ExecutionContext, NodeResult, executor, image_data_url, in_thread, stream


@executor("save_to_disk")
async def save_to_disk(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    items = stream(inputs.get("media")) or stream(inputs.get("text")) or stream(inputs.get("data"))
    if not items:
        raise RuntimeError("save_to_disk: nothing to save. Connect a media or text stream.")
    loader = next((n for n in ctx.plan.nodes_by_id.values() if n.type == "dataset_loader"), None)
    captions = stream(inputs.get("text"))
    saved, failed = 0, []
    for index, item in enumerate(items):
        if ctx.should_stop():
            break
        try:
            await in_thread(export_forged_item, item, node.params, loader.params if loader else None, index,
                            captions[index].caption if index < len(captions) else None)
            saved += 1
            await ctx.progress(node.id, index + 1, len(items))
        except Exception as exc:
            failed.append(f"{item.path.name}: {exc}")
            await ctx.log("warn", f"[SaveToDisk] Skipped {item.path.name}: {exc}")
    if not saved:
        raise RuntimeError(f"save_to_disk: no file could be written. {failed[:1]}")
    return NodeResult(values={"passthrough": items}, label="Saved", value=f"{saved}/{len(items)}",
                      details={"output_dir": str(node.params.get("output_dir", "")), "failed": failed[:20]})


def _describe(value: Any) -> NodeResult:
    if isinstance(value, list) and value and isinstance(value[0], Item):
        if value[0].path.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS:
            entries = build_gallery(value)
            first = entries[0]
            shape = f"{len(value)} item(s)"
            preview = first["src"] if first["src"].startswith("data:") else image_data_url(value[0].render()[0])
            return NodeResult(label="Probe", value=shape, preview=preview,
                              details={"detected_type": "MEDIA", "kind": "media", "shape": shape, "gallery": entries, "total": len(value)})
        captions = "\n\n".join(f"{i.caption or i.path.name}" for i in value[:50])
        return NodeResult(label="Probe", value=f"{len(value)} item(s)",
                          details={"detected_type": "TEXT", "kind": "text", "text": captions[:4000]})
    text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    return NodeResult(label="Probe", value=type(value).__name__,
                      details={"detected_type": "ANY", "kind": "json", "text": text[:4000]})


@executor("data_preview")
async def data_preview(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    value = inputs.get("data")
    edge = next((e for e in ctx.plan.edges if e.target == node.id), None)
    if edge is not None and edge.source_handle == "text" and isinstance(value, list) and value:
        captions = "\n\n".join(f"[{n}/{len(value)}] {i.caption or '(no caption)'}" for n, i in enumerate(value[:100], 1))
        result = NodeResult(label="Probe", value=f"{len(value)} caption(s)",
                            details={"detected_type": "TEXT", "kind": "text", "text": captions[:8000]})
    else:
        result = await in_thread(_describe, value)
    source = ctx.plan.nodes_by_id.get(edge.source) if edge else None
    result.details["source"] = f"{source.type}.{edge.source_handle}" if source else "unconnected"
    result.values = {"passthrough": value}
    return result


@executor("reroute")
async def reroute(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    value = inputs.get("in")
    return NodeResult(values={"out": value}, label="Reroute", value="connected" if value is not None else "unconnected")
