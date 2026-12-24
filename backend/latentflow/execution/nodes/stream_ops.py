"""Running stream nodes."""

from __future__ import annotations

from typing import Any

from PIL import Image

from latentflow.core.types import GraphNode
from latentflow.engine.media import media_kind
from latentflow.execution.core import ExecutionContext, NodeResult, executor, image_data_url, in_thread, stream
from latentflow.streams import STREAMS, StreamNode
from latentflow.streams.base import StreamContext


def _register(operation: StreamNode) -> None:
    @executor(operation.name)
    async def run(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
        streams = {}
        for port in operation.inputs:
            items = stream(inputs.get(port.id))
            if not items and port.required:
                raise RuntimeError(f"{operation.title}: connect the '{port.label}' input.")
            if items:
                streams[port.id] = items
        settings = {p.name: node.params.get(p.name, p.default) for p in operation.params}
        outputs, report = await in_thread(operation.run, streams, settings,
                                          StreamContext(ctx.workspace, ctx.thread_progress(node.id), ctx.should_stop))
        await ctx.log("info", f"[{operation.title}] {report}")
        main = outputs.get("media") or []
        preview = None
        if main and media_kind(main[0].path) == "image":
            image: Image.Image = (await in_thread(main[0].render))[0]
            preview = image_data_url(image)
        return NodeResult(values=outputs, label=operation.title, value=f"{len(main)} items", preview=preview,
                          details={"report": report})


for _operation in STREAMS.values():
    _register(_operation)
