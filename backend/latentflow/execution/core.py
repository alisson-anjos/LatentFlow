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
import hashlib
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Awaitable, Callable

from PIL import Image

from latentflow.core.types import CompiledPlan, GraphNode
from latentflow.engine.data_pipeline import Item
from latentflow.engine.media import media_kind, still_image
from latentflow.execution.reuse import GraphReuse, item_key, settings_key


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
    should_save_now: Callable[[], bool] = lambda: False
    clear_save_now: Callable[[], None] = lambda: None
    on_progress: Callable[[str, int, int, str | None], Awaitable[None]] | None = None
    on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None
    reuse: GraphReuse | None = None
    reuse_scope: str = ""
    step_offset: int | None = None

    async def progress(self, node_id: str, done: int, total: int, preview: str | None = None) -> None:
        """Long running nodes report every processed item."""
        if self.on_progress:
            await self.on_progress(node_id, done, total, preview)

    def thread_progress(self, node_id: str, every: float = 0.4) -> Callable[[int, int], None]:
        """A ``(done, total)`` callback for work running in a thread (``in_thread``): it hands the progress to the event
        loop, at most every ``every`` seconds plus the last item, so a node that reads a big dataset in the
        background still moves on screen."""
        if self.on_progress is None:
            return lambda done, total: None
        loop = asyncio.get_running_loop()
        last = [0.0]

        def report(done: int, total: int) -> None:
            now = time.monotonic()
            if done < total and now - last[0] < every:
                return
            last[0] = now
            try:
                asyncio.run_coroutine_threadsafe(self.progress(node_id, done, total), loop)
            except RuntimeError:  # the loop is closing
                pass

        return report

    async def emit(self, event: dict[str, Any]) -> None:
        """Send a UI event (for example an alert sound)."""
        if self.on_event:
            if self.step_offset is not None and event.get("type") == "step_metrics" and not event.get("no_loss"):
                event = dict(event, step=self.step_offset + event["step"], max_steps=self.plan.summary["steps"])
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


_REUSABLE_NODES = {"vae_encoder", "text_encoder", "vae_decoder"}


def _reuse_key(
    node: GraphNode,
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    origins: dict[str, tuple[str, str, str | None]],
) -> str | None:
    signatures = []
    for port, value in sorted(inputs.items()):
        source, handle, version = origins[port]
        if isinstance(value, list) and all(isinstance(item, Item) for item in value):
            signature = [item_key(item) for item in value]
        elif version is not None:
            signature = version
        else:
            return None
        signatures.append((port, source, handle, signature))

    settings = [settings_key(node.params, ctx.resolve_path)]
    if node.type in {"vae_encoder", "text_encoder"}:
        dit = next((n for n in ctx.plan.nodes_by_id.values() if n.type == "dit_model"), None)
        if dit is not None:
            settings.append(settings_key(dit.params, ctx.resolve_path))
    raw = json.dumps((node.type, settings, signatures), sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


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
    versions: dict[tuple[str, str], str] = {}
    for node in nodes:
        if ctx.should_stop():
            break
        inputs: dict[str, Any] = {}
        origins = {}
        known_inputs: dict[int, str] = {}
        for edge in ctx.plan.edges:
            if edge.target == node.id and edge.source in results:
                value = results[edge.source].values.get(edge.source_handle)
                if node.type == "data_preview" and edge.target_handle in ("data", "comparison"):
                    inputs.setdefault("preview_sources", []).append((edge, value))
                else:
                    inputs[edge.target_handle] = value
                    version = versions.get((edge.source, edge.source_handle))
                    origins[edge.target_handle] = (edge.source, edge.source_handle, version)
                    if version is not None:
                        known_inputs[id(value)] = version
        if on_node_start:
            await on_node_start(node.id)
        cache = ctx.reuse if node.type in _REUSABLE_NODES else None
        key = await in_thread(_reuse_key, node, ctx, inputs, origins) if cache else None
        slot = (ctx.reuse_scope, node.id)
        if cache is not None and key is not None:
            cached = cache.get(slot, key)
            if cached is not None:
                results[node.id] = cached.result
                for handle in cached.result.values:
                    versions[node.id, handle] = cached.version
                await ctx.log("info", f"[Cache] Reused {node.type} ({node.id}).")
                continue
        offsets = ctx.plan.summary.get("step_offsets", {})
        local = replace(ctx, step_offset=offsets[node.id]) if len(offsets) > 1 and node.id in offsets else ctx
        try:
            result = await get_executor(node.type)(node, inputs, local)
        except Exception as exc:
            # Preserve the original exception type for callers that handle specific failures.
            # The last pulse may point at a helper node rather than the failing executor.
            if not hasattr(exc, "latentflow_node_id"):
                setattr(exc, "latentflow_node_id", node.id)
            raise
        results[node.id] = result
        version = None
        if cache is not None and key is not None and not ctx.should_stop():
            version = cache.put(slot, key, result)
        for handle, value in result.values.items():
            output_version = version or known_inputs.get(id(value))
            if output_version is not None:
                versions[node.id, handle] = output_version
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
