"""Node execution framework.

A node's *spec* lives in ``latentflow.nodes``; its *behaviour* lives in one module under
``latentflow.execution.nodes`` and is registered with ``@executor("node_type")``.
Executors are small, UI-agnostic functions: values flow along graph edges, services come
from :class:`ExecutionContext`. Adding a node never requires editing the runner.
"""

from __future__ import annotations

import asyncio
import traceback
import base64
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from PIL import Image

from latentflow.core.types import CompiledPlan, GraphNode
from latentflow.engine.data_pipeline import Item
from latentflow.engine.media import media_kind, still_image


def input_previews(paths: tuple[Path, ...]) -> list[dict[str, str]]:
    entries = []
    for index, path in enumerate(paths, 1):
        kind = media_kind(path)
        src = ""
        if kind in ("image", "video"):
            try:
                src = image_data_url(still_image(path), 240)
            except Exception:
                # Preview decoding must not prevent the workflow from loading.
                pass
        entries.append({"label": f"Input {index}", "kind": kind, "src": src,
                        "filename": path.name, "folder": path.parent.name})
    return entries


@dataclass
class Encoded:
    """One encoded sample carried on a latent, conditioning, or prediction wire."""

    item: Item
    tensors: dict[str, Any]


@dataclass
class NodeResult:
    """What a node produced: values per output port plus what the UI should show."""

    values: dict[str, Any] = field(default_factory=dict)
    label: str = "Status"
    value: str = "done"
    preview: str | None = None  # browser image URL
    details: dict[str, Any] = field(default_factory=dict)
    #: pictures shown beside the preview, such as the references of the first dataset item
    preview_inputs: list[dict[str, str]] = field(default_factory=list)

    def snapshot(self) -> dict[str, Any]:
        out: dict[str, Any] = {"primary_label": self.label, "primary_value": self.value[:80], "details": self.details}
        if self.preview:
            out["preview_image"] = self.preview
        if self.preview_inputs:
            out["guide_items"] = self.preview_inputs
        return out


@dataclass
class ExecutionContext:
    plan: CompiledPlan
    workspace: Path
    log: Callable[[str, str], Awaitable[None]]
    should_stop: Callable[[], bool] = lambda: False
    on_progress: Callable[[str, int, int, str | None], Awaitable[None]] | None = None
    on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None

    async def progress(self, node_id: str, done: int, total: int, preview: str | None = None) -> None:
        """Long running nodes report every processed item."""
        if self.on_progress:
            await self.on_progress(node_id, done, total, preview)

    async def emit(self, event: dict[str, Any]) -> None:
        """Send a UI event (for example an alert sound)."""
        if self.on_event:
            await self.on_event(event)

    def resolve_path(self, raw: str) -> Path:
        """Relative paths are relative to the project root (the parent of the workspace)."""
        p = Path(raw).expanduser()
        if not p.is_absolute() and not p.exists():
            candidate = self.workspace.parent / p
            if candidate.exists():
                return candidate
        return p

    def connected(self, node_id: str, port: str) -> bool:
        return any(e.target == node_id and e.target_handle == port for e in self.plan.edges)


Executor = Callable[[GraphNode, dict[str, Any], ExecutionContext], Awaitable[NodeResult]]
_EXECUTORS: dict[str, Executor] = {}


def executor(node_type: str) -> Callable[[Executor], Executor]:
    def register(fn: Executor) -> Executor:
        if node_type in _EXECUTORS:
            raise ValueError(f"Executor already registered for '{node_type}'")
        _EXECUTORS[node_type] = fn
        return fn

    return register


def get_executor(node_type: str) -> Executor | None:
    return _EXECUTORS.get(node_type)


def implemented_node_types() -> set[str]:
    return set(_EXECUTORS)


class NodeNotImplementedError(RuntimeError):
    def __init__(self, node_type: str) -> None:
        super().__init__(f"Node '{node_type}' is not implemented yet, so this graph cannot be executed through it.")
        self.node_type = node_type


async def execute_graph(
    ctx: ExecutionContext,
    on_node_start: Callable[[str], Awaitable[None]] | None = None,
) -> dict[str, NodeResult]:
    """Run every node of the plan once, in topological order, passing values along edges."""
    nodes = [ctx.plan.nodes_by_id[n] for n in ctx.plan.execution_order if n in ctx.plan.nodes_by_id]
    # Fail before doing any work if something downstream cannot run.
    for node in nodes:
        if get_executor(node.type) is None:
            raise NodeNotImplementedError(node.type)

    results: dict[str, NodeResult] = {}
    for node in nodes:
        if ctx.should_stop():
            break
        inputs: dict[str, Any] = {}
        for edge in ctx.plan.edges:
            if edge.target == node.id and edge.source in results:
                value = results[edge.source].values.get(edge.source_handle)
                if node.type == "data_preview" and edge.target_handle in ("data", "comparison"):
                    inputs.setdefault("preview_sources", []).append((edge, value))
                else:
                    inputs[edge.target_handle] = value
        if on_node_start:
            await on_node_start(node.id)
        results[node.id] = await get_executor(node.type)(node, inputs, ctx)
    return results


# --- shared helpers -------------------------------------------------------------

def image_data_url(image: Image.Image, max_side: int = 768) -> str:
    thumb = image.convert("RGB")
    thumb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    thumb.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def stream(value: Any) -> list[Item]:
    """Media / text / guide ports all carry a list of Items."""
    return list(value) if isinstance(value, list) else []


async def in_thread(fn: Callable[..., Any], *args: Any) -> Any:
    return await asyncio.to_thread(_cleaning_up, fn, *args)


def _cleaning_up(fn: Callable[..., Any], *args: Any) -> Any:
    try:
        return fn(*args)
    except BaseException as exc:
        # An error inside torch.utils.checkpoint leaves its tensor hooks installed on this thread until the
        # interrupted frames are released, and they have to be released here: otherwise every later training
        # that lands on this worker thread fails in backward.
        traceback.clear_frames(exc.__traceback__)
        raise
