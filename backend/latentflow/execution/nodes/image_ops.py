"""Running image operation nodes: the operation is attached to every item; pixels are touched when rendered."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from PIL import Image

from latentflow.core.types import GraphNode
from latentflow.engine.data_pipeline import Item, representative_frame
from latentflow.engine.media import media_kind
from latentflow.execution.core import ExecutionContext, NodeResult, executor, image_data_url, in_thread, stream
from latentflow.execution.item_pictures import item_pictures
from latentflow.transforms import OPERATIONS, AppliedOp, ImageOp


def _current(item: Item) -> Image.Image:
    """The picture as it arrives at this node."""
    if media_kind(item.path) == "image":
        with Image.open(item.path) as source:
            image = source.convert("RGBA" if source.mode in ("RGBA", "LA", "PA") else "RGB")
    else:
        image = representative_frame(item.path)
    return item.operated(image)


def attach(operation: ImageOp, item: Item, settings: dict[str, Any], guides: bool) -> Item:
    if operation.name == "image_crop_face" and media_kind(item.path) == "video":
        from latentflow.engine.video import sample_frames
        boxes = [operation.prepare(frame, settings)["box"] for frame in sample_frames(item, 7)]
        faces = [box for box in boxes if box != (0, 0, 1, 1)]
        # A fixed envelope avoids per-frame crop jitter.
        box = tuple(f(axis) for f, axis in zip((min, min, max, max), zip(*faces))) if faces else (0, 0, 1, 1)
        values = {**settings, "box": box}
    else:
        values = operation.prepare(_current(item), settings) if operation.needs_prepare else settings
    return replace(item, ops=(*item.ops, AppliedOp.of(operation.name, values, guides)))


def _register(operation: ImageOp) -> None:
    @executor(operation.name)
    async def run(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
        items = stream(inputs.get("media")) or stream(inputs.get("text"))
        if not items:
            raise RuntimeError(f"{operation.title}: connect a media stream.")
        settings = {p.name: node.params.get(p.name, p.default) for p in operation.params}
        guides = operation.on_guides or bool(node.params.get("apply_to_guides", False))
        out = []
        for index, item in enumerate(items, start=1):
            if ctx.should_stop():
                break
            out.append(await in_thread(attach, operation, item, settings, guides))
            if operation.needs_prepare:
                await ctx.progress(node.id, index, len(items))
        before = await in_thread(_current, items[0])
        after = await in_thread(_current, out[0])
        summary = f"{before.width}×{before.height} → {after.width}×{after.height}"
        return NodeResult(values={"media": out, "text": out, "guide": stream(inputs.get("guide"))}, label=operation.title,
                          value=f"{len(out)} · {after.width}×{after.height}", preview=image_data_url(after),
                          preview_inputs=(await in_thread(item_pictures, out[0]))[1] if out[0].guides else [],
                          details={"report": summary})


for _operation in OPERATIONS.values():
    _register(_operation)
