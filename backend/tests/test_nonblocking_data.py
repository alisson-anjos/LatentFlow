"""Reading a dataset never freezes the Studio: the slow parts run in threads, so the event loop keeps answering."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

import latentflow.nodes  # noqa: F401  (registers the node types)
from latentflow.core import GraphCompiler, GraphEdge, GraphNode, GraphPayload
from latentflow.engine import data_pipeline
from latentflow.execution import ExecutionContext
from latentflow.execution.nodes import data_sources
from latentflow.training import data as training_data
from latentflow.training.data import collect_items


async def _log(level: str, message: str) -> None:
    pass


def _ticks_while(work) -> tuple[object, int]:
    """Runs `work` with a 10 ms ticker beside it: how many times the event loop got to tick."""

    async def main():
        ticks = 0
        done = asyncio.Event()

        async def ticker():
            nonlocal ticks
            while not done.is_set():
                ticks += 1
                await asyncio.sleep(0.01)

        task = asyncio.create_task(ticker())
        try:
            return await work(), ticks
        finally:
            done.set()
            await task

    result, ticks = asyncio.run(main())
    return result, ticks


def _plan(folder: Path, **params):
    return GraphCompiler.compile(GraphPayload(name="t", nodes=[
        GraphNode(id="ds", type="dataset_loader",
                  params={"source_type": "local_folder", "source_uri": str(folder), "modality": "image", **params})],
        edges=[]))


def test_reading_the_dataset_folder_leaves_the_loop_free(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    Image.new("RGB", (64, 64), "red").save(tmp_path / "a.png")
    slow = data_sources.resolve_dataset_selection

    def slow_listing(*args, **kwargs):  # a big folder on a slow drive
        time.sleep(0.5)
        return slow(*args, **kwargs)

    monkeypatch.setattr(data_sources, "resolve_dataset_selection", slow_listing)
    plan = _plan(tmp_path)
    _, ticks = _ticks_while(lambda: collect_items(
        plan, lambda sub: ExecutionContext(plan=sub, workspace=tmp_path, log=_log), 64, 16))
    assert ticks >= 20, ticks  # blocked, the ticker would have run once or twice


def test_measuring_clips_leaves_the_loop_free(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    Image.new("RGB", (64, 64), "red").save(tmp_path / "a.png")
    real = training_data._sized_items

    def slow_sizing(*args):  # measuring many 4K clips
        time.sleep(0.5)
        return real(*args)

    monkeypatch.setattr(training_data, "_sized_items", slow_sizing)
    plan = _plan(tmp_path)
    _, ticks = _ticks_while(lambda: collect_items(
        plan, lambda sub: ExecutionContext(plan=sub, workspace=tmp_path, log=_log), 64, 16))
    assert ticks >= 20, ticks


def test_clips_are_counted_from_packets_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = tmp_path / "clip.mp4"
    with av.open(str(clip), "w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = 64, 48, "yuv420p"
        stream.options = {"bf": "3"}
        for i in range(37):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 6, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(clip)) as container:
        decoded = sum(1 for _ in container.decode(video=0))
    assert data_pipeline.probe_video(clip) == (64, 48, decoded, 24.0) and decoded == 37

    opened = []
    real_open = data_pipeline._open_video
    monkeypatch.setattr(data_pipeline, "_open_video", lambda path: opened.append(path) or real_open(path))
    data_pipeline.probe_video(clip)
    assert opened == []  # measured once per file
    clip.touch()
    import os
    os.utime(clip, ns=(time.time_ns(), time.time_ns() + 1_000_000))
    data_pipeline.probe_video(clip)
    assert len(opened) == 1  # a changed file is measured again


def test_long_data_steps_report_progress(tmp_path: Path) -> None:
    """While they work in the background, the Dataset Loader and the stream nodes move their card and the training
    start reports how much of the dataset is measured."""
    for i in range(130):
        Image.new("RGB", (64, 64), "red").save(tmp_path / f"{i:03d}.png")
        (tmp_path / f"{i:03d}.txt").write_text("a red square", encoding="utf-8")
    plan = GraphCompiler.compile(GraphPayload(name="t", nodes=[
        GraphNode(id="ds", type="dataset_loader",
                  params={"source_type": "local_folder", "source_uri": str(tmp_path), "modality": "image"}),
        GraphNode(id="bp", type="bucket_planner", params={"target_resolutions": "64", "bucket_step": "16",
                                                          "min_bucket_reso": 32}),
        GraphNode(id="vae", type="vae_encoder"),
    ], edges=[
        GraphEdge(id="a", source="ds", source_handle="media", target="bp", target_handle="media"),
        GraphEdge(id="b", source="bp", source_handle="media", target="vae", target_handle="media"),
    ]))
    cards: list[tuple[str, int, int]] = []
    measured: list[tuple[int, int]] = []

    async def on_progress(node_id: str, done: int, total: int, preview) -> None:
        cards.append((node_id, done, total))

    items = asyncio.run(collect_items(
        plan, lambda sub: ExecutionContext(plan=sub, workspace=tmp_path, log=_log, on_progress=on_progress),
        64, 16, progress=lambda done, total, stage: measured.append((done, total))))
    assert len(items) == 130
    for node_id in ("ds", "bp"):
        seen = [(done, total) for nid, done, total in cards if nid == node_id]
        assert seen and seen[-1][0] == seen[-1][1] == 130, (node_id, seen)  # it ends on "130/130"
    assert measured == []  # every item already had its bucket: nothing left to measure


def test_measuring_clips_reports_each_one(tmp_path: Path) -> None:
    from latentflow.engine.data_pipeline import Item

    clips = []
    for n in range(3):
        clip = tmp_path / f"c{n}.mp4"
        with av.open(str(clip), "w") as container:
            stream = container.add_stream("libx264", rate=8)
            stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = 64, 64, "yuv420p"
            for i in range(9):
                frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), i * 20, dtype=np.uint8), format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        clips.append(Item(path=clip, bucket=(64, 64)))
    measured: list[tuple[int, int]] = []
    out = training_data._sized_items(clips, 64, 16, 9, None, lambda done, total, stage: measured.append((done, total, stage)))
    assert [i.frames for i in out] == [9, 9, 9]
    assert measured == [(1, 3, "frames"), (2, 3, "frames"), (3, 3, "frames")]  # per target, not per pass


def test_each_measuring_pass_counts_the_targets_once(tmp_path: Path) -> None:
    """100 clips are 1..100 while their sizes are read, then 1..100 while their frames are counted (not 1..200)."""
    from latentflow.engine.data_pipeline import Item

    clip = tmp_path / "c.mp4"
    with av.open(str(clip), "w") as container:
        stream = container.add_stream("libx264", rate=8)
        stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = 320, 320, "yuv420p"  # above the 256 px minimum
        for i in range(9):
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.full((320, 320, 3), i, dtype=np.uint8), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    copies = []
    for n in range(4):
        target = tmp_path / f"c{n}.mp4"
        target.write_bytes(clip.read_bytes())
        copies.append(Item(path=target))
    seen: list[tuple[int, int, str]] = []
    training_data._sized_items(copies, 320, 16, 9, None, lambda done, total, stage: seen.append((done, total, stage)))
    for stage in ("sizes", "frames"):
        mine = [(d, t) for d, t, s in seen if s == stage]
        assert mine[-1] == (4, 4) and all(t == 4 for _, t in mine), (stage, seen)
