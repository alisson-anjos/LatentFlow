"""Nodes that consume or observe streams: export, probe, reroute."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from latentflow.core.types import GraphNode
from latentflow.engine.data_pipeline import Item
from latentflow.engine.dataset_forge import export_forged_item
from latentflow.execution.gallery import build_gallery, preview_values
from latentflow.execution.core import ExecutionContext, NodeResult, executor, in_thread, stream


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


@executor("data_preview")
async def data_preview(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    sources = sorted(inputs.get("preview_sources") or [], key=lambda source: source[0].target_handle != "data")
    if not sources:
        sources = [(None, inputs["data"])] if "data" in inputs else []
    pages = []
    raw_items = []
    labels = []
    for edge, value in sources:
        upstream = ctx.plan.nodes_by_id.get(edge.source) if edge else None
        label = f"{'A' if edge.target_handle == 'data' else 'B'} · {upstream.type}.{edge.source_handle}" if upstream else ""
        labels.append(label)
        items = preview_values(value)
        raw_items.extend(items)
        grouped_guides = edge and edge.source_handle == "guide" and any(
            isinstance(item, Item) and item.guides for item in items
        )
        if grouped_guides:
            for item in items:
                if isinstance(item, Item):
                    for path in item.guides:
                        reference = replace(item, path=path, guides=(), seed=item.draw_seed,
                                            ops=tuple(op for op in item.ops if op.guides))
                        channel = "A" if edge.target_handle == "data" else "B"
                        pages.append((reference, f"{channel} · {path.parent.name} · {item.path.name}", False))
        else:
            pages.extend((item, label, bool(edge and edge.source_handle == "text")) for item in items)
    gallery = await in_thread(build_gallery, pages, ctx.workspace)
    kinds = {entry["kind"] for entry in gallery}
    detected = next(iter(kinds)).upper() if len(kinds) == 1 else "MIXED" if kinds else "EMPTY"
    # Preserve a single upstream value; combine multiple inputs in wire order.
    passthrough = sources[0][1] if len(sources) == 1 else raw_items
    return NodeResult(values={"passthrough": passthrough}, label="Probe", value=f"{len(gallery)} item(s)",
                      preview=next((entry["src"] for entry in gallery if entry.get("kind") in ("image", "video")
                                    and entry.get("src")), None),
                      details={"detected_type": detected, "kind": "gallery", "gallery": gallery,
                               "total": len(gallery), "source": labels[0] if len(labels) == 1 else ""})


@executor("reroute")
async def reroute(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    value = inputs.get("in")
    return NodeResult(values={"out": value}, label="Reroute", value="connected" if value is not None else "unconnected")


@executor("merge_signals")
async def merge_signals(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    if "a" not in inputs or "b" not in inputs:
        raise RuntimeError("Merge Signals: connect both Input A and Input B.")
    merged = []
    for key in ("a", "b"):
        value = inputs[key]
        merged.extend(value if isinstance(value, (list, tuple)) else [value])
    return NodeResult(values={"items": merged}, label="Items", value=str(len(merged)))
