"""Training samples come from running the graph's data nodes, so what you preview is what you train on."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

from latentflow.core.types import CompiledPlan
from latentflow.engine.data_pipeline import Item, plan_buckets, probe_video
from latentflow.engine.dataset_stream import IMAGE_EXTS
from latentflow.execution import ExecutionContext, execute_graph
from latentflow.training.config import DATA_NODES


#: where the picture stream enters the model side of a graph, in order of preference
_CONSUMERS = ("vae_encoder", "latent_cache", "dit_model", "text_encoder")


def _training_stream(plan: CompiledPlan, nodes: dict, edges: list, data_ids: list[str], results: dict) -> list[Item]:
    """The output wired into the model; a graph with side branches (previews, validation splits) stays unambiguous."""
    for consumer in _CONSUMERS:
        empty_media_inputs = []
        for edge in plan.edges:
            target = plan.nodes_by_id.get(edge.target)
            if edge.source not in nodes or target is None or target.type != consumer:
                continue
            if consumer == "vae_encoder" and edge.target_handle != "media":
                continue
            values = results[edge.source].values
            found = values.get(str(edge.source_handle))
            if isinstance(found, list) and found and isinstance(found[0], Item):
                return found
            if consumer == "vae_encoder":
                empty_media_inputs.append(f"{edge.source}.{edge.source_handle}")
        if empty_media_inputs:
            raise RuntimeError(f"No training media reached VAE Encoder from {', '.join(empty_media_inputs)}.")
    # otherwise the stream leaving the last data node that no other data node consumes
    consumed = {e.source for e in edges}
    final = [results[n] for n in data_ids if n not in consumed and results[n].values.get("media")]
    if not final:
        raise RuntimeError("The data nodes produced no media.")
    return final[-1].values["media"]


async def collect_items(plan: CompiledPlan, ctx_factory, resolution: int, multiple: int,
                        video_frames: int = 0, fit_frames=None, live=None, progress=None, held_out=None, outputs=None) -> list[Item]:
    """The items the data nodes produce, bucketed and with frame counts. `progress(done, total, stage)` is called
    from a worker thread while the targets are measured: their sizes, then their frame counts. ``outputs`` (a dict)
    receives the result of every data node."""
    data_ids = [n for n in plan.execution_order if plan.nodes_by_id[n].type in DATA_NODES]
    if not data_ids:
        raise RuntimeError("Training needs a Dataset Loader (or Load Image) node.")
    nodes = {n: plan.nodes_by_id[n] for n in data_ids}
    edges = [e for e in plan.edges if e.source in nodes and e.target in nodes]
    sub = plan.model_copy(update={"nodes_by_id": nodes, "edges": edges, "execution_order": data_ids})
    ctx: ExecutionContext = ctx_factory(sub)
    results = await execute_graph(ctx, on_node_start=live.node_started if live else None)
    if live:
        await live.finished(results)
    if outputs is not None:
        outputs.update(results)
    items: list[Item] = _training_stream(plan, nodes, edges, data_ids, results)
    videos = [i for i in items if i.path.suffix.lower() not in IMAGE_EXTS]
    if videos and not video_frames:
        raise RuntimeError("This backend trains on images only; add a Video Frame Extractor before training on video.")
    preserve_native_grid = any(
        n.type == "dit_model" and n.params.get("h3_local_residual")
        and n.params.get("architecture") == "MiniMax-H3-Video-Ref2VA"
        for n in plan.nodes_by_id.values()
    )
    if held_out is not None:
        from latentflow.training.validation import connected
        evaluator = connected(plan, "validation_evaluator")
        if evaluator:
            edge = next((e for e in plan.edges if e.target == evaluator.id and e.target_handle == "validation"), None)
            if not edge or edge.source not in results:
                raise ValueError("Connect a validation stream to Validation Evaluator.")
            validation = results[edge.source].values[edge.source_handle]
            if {i.path.resolve() for i in validation} & {i.path.resolve() for i in items}:
                raise ValueError("Training and validation sources overlap.")
            limit = max(1, int(evaluator.params.get("limit", 8)))
            held_out.extend(await asyncio.to_thread(_sized_items, validation[:limit], resolution, multiple,
                                                    video_frames, fit_frames, None, preserve_native_grid))
            if not held_out:
                raise ValueError("No validation samples. Increase the split or add more source files.")
    # sizing reads every clip: in a thread, so the Studio keeps answering while a big dataset is measured
    return await asyncio.to_thread(
        _sized_items, items, resolution, multiple, video_frames, fit_frames, progress, preserve_native_grid
    )


def _sized_items(items: list[Item], resolution: int, multiple: int, video_frames: int, fit_frames,
                 progress=None, preserve_native_grid: bool = False) -> list[Item]:
    """Buckets for items without one, and frame counts for clips; blocking work (files are opened).
    `progress(done, total, stage)` counts the targets of each pass: "sizes", then "frames"."""
    report = progress or (lambda done, total, stage: None)
    if preserve_native_grid:
        # Tracks are precomputed on the exact video grid. Never rebucket them.
        items = [
            replace(i, bucket=probe_video(i.path)[:2]) if i.bucket is None and i.path.suffix.lower() not in IMAGE_EXTS else i
            for i in items
        ]
    unbucketed = [i for i in items if i.bucket is None]
    if unbucketed:
        bucketed, _ = plan_buckets(
            unbucketed,
            {"target_resolutions": str(resolution), "bucket_step": multiple, "no_upscale": False,
             "min_bucket_reso": 256, "max_bucket_reso": 2048, "max_aspect_ratio": 3.0},
            lambda done, total: report(done, total, "sizes"),
        )
        planned = {i.path: i.bucket for i in bucketed}
        items = [i if i.bucket else replace(i, bucket=planned.get(i.path)) for i in items]
        items = [i for i in items if i.bucket]
    if video_frames:
        # clips without a temporal bucket get as many frames as they have, up to the dataset setting
        unsized = sum(1 for i in items if i.path.suffix.lower() not in IMAGE_EXTS and not i.frames)
        counted = 0
        sized = []
        for item in items:
            if item.path.suffix.lower() not in IMAGE_EXTS:
                if not item.frames:
                    counted += 1
                    report(counted, unsized, "frames")
                wanted = item.frames or min(probe_video(item.path)[2], video_frames)
                item = replace(item, frames=fit_frames(wanted) if fit_frames else (max(wanted, 1) - 1) // 8 * 8 + 1)
            sized.append(item)
        items = sized
    bad = [i for i in items if i.bucket[0] % multiple or i.bucket[1] % multiple]
    if bad:
        raise RuntimeError(f"Bucket sizes must be multiples of {multiple} for this model; set 'Divisibility Step' accordingly.")
    return items
