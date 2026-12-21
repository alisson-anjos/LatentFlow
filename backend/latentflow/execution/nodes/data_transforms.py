"""Nodes that transform item streams: augmentation, filtering, bucketing, frame extraction."""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Any

from latentflow.core.types import GraphNode
from latentflow.engine.data_pipeline import Item, run_data_node
from latentflow.engine.dataset_forge import apply_dataset_augment, dataset_target_size
from latentflow.engine.dataset_stream import IMAGE_EXTS
from latentflow.execution.core import ExecutionContext, NodeResult, executor, image_data_url, in_thread, stream


def _inputs(inputs: dict[str, Any]) -> list[Item]:
    return stream(inputs.get("media")) or stream(inputs.get("text"))


def _outputs(items: list[Item], inputs: dict[str, Any]) -> dict[str, Any]:
    return {"media": items, "text": items, "guide": stream(inputs.get("guide"))}


def _preview(items: list[Item]) -> str | None:
    if not items or items[0].path.suffix.lower() not in IMAGE_EXTS:
        return None
    return image_data_url(items[0].render()[0])


async def _stream_node(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    items = _inputs(inputs)
    if not items:
        raise RuntimeError(f"{node.type}: no input items. Connect a media source.")
    # the node's card counts the items while it works in the background (a big folder of clips takes a while)
    out, report = await in_thread(run_data_node, node.type, items, dict(node.params), ctx.workspace / "cache" / "frames",
                                  ctx.thread_progress(node.id))
    await ctx.log("info", f"[{node.type}] {report}")
    if not out:
        raise RuntimeError(f"{node.type}: no items left ({report}).")
    return NodeResult(values=_outputs(out, inputs), label="Items", value=f"{len(out)} from {len(items)}",
                      preview=_preview(out), details={"report": report})


@executor("dataset_filter")
async def dataset_filter(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    if not ctx.connected(node.id, "reward"):
        return await _stream_node(node, inputs, ctx)
    scores = inputs.get("reward")
    if not isinstance(scores, dict) or not scores:
        raise RuntimeError("Dataset Filter: the connected VLM Score input produced no scores (use the 'dataset_curator' role).")
    floor = float(node.params.get("min_vlm_score", 0.0) or 0.0)
    items = _inputs(inputs)
    passing = [replace(i, score=scores[str(i.path)]) for i in items if scores.get(str(i.path), -1.0) >= floor]
    await ctx.log("info", f"[dataset_filter] VLM score >= {floor:g}: kept {len(passing)} of {len(items)}")
    if not passing:
        given = sorted((scores.get(str(i.path)) for i in items if str(i.path) in scores), reverse=True)
        found = f"The scores were {', '.join(f'{v:g}' for v in given[:8])}{'...' if len(given) > 8 else ''} (best {given[0]:g})." if given else ""
        raise RuntimeError(f"Dataset Filter: none of the {len(items)} file(s) reached the minimum VLM score of {floor:g}. {found} "
                           "Lower 'Min VLM Score' on this node, add more files, or remove the score connection.")
    return await _stream_node(node, {**inputs, "media": passing, "text": passing}, ctx)


executor("bucket_planner")(_stream_node)
executor("video_frame_extractor")(_stream_node)


@executor("dataset_augment")
async def dataset_augment(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    """Augmentation is applied per image when previewing or exporting; the stream carries the settings."""
    items = _inputs(inputs)
    if not items:
        raise RuntimeError("dataset_augment: no input items. Connect a media source.")
    loader = next((n for n in ctx.plan.nodes_by_id.values() if n.type == "dataset_loader"), None)
    fallback_size = dataset_target_size(loader.params if loader else None)
    params = dict(node.params)
    variants = max(0, min(16, int(params.pop("cached_variations", 0) or 0)))
    if variants:
        out = [
            item.augmented(params, item.bucket or fallback_size, random.Random(f"{item.draw_seed}:{variant}"))
            for variant in range(variants)
            for item in items
        ]
        await ctx.log("info", f"[Augment] {variants} repeatable media variation(s) per input | {len(out)} items")
    else:
        out = [item.augmented(params, item.bucket or fallback_size) for item in items]
    preview, applied, note = None, [], "clip augmentation"
    if items[0].path.suffix.lower() in IMAGE_EXTS:
        image, applied = await in_thread(out[0].render)
        preview, note = image_data_url(image), "unchanged (random draw selected no operation)"
    else:
        from latentflow.engine.video import iter_item
        preview = image_data_url(await in_thread(lambda: next(iter_item(out[0]))))
        applied = [note]
    summary = ", ".join(applied) or note
    await ctx.log("info", f"[Augment] {items[0].path.name} -> {summary}")
    return NodeResult(values=_outputs(out, inputs), label="Augmented" if applied else "Unchanged", value=summary,
                      preview=preview, details={"applied_ops": applied})
