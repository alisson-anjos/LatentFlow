"""While training, every data node shows its own output: the loader the whole pair, the crop the same crop on both."""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import latentflow.nodes  # noqa: F401  registers the operations
from latentflow.core.types import CompiledPlan, GraphEdge, GraphNode
from latentflow.engine.data_pipeline import Item
from latentflow.engine.video import frame_at, load_clip
from latentflow.execution import ExecutionContext
from latentflow.execution.core import NodeResult, image_data_url
from latentflow.execution.item_pictures import item_pictures
from latentflow.training.data import collect_items
from latentflow.training.node_outputs import NodeOutputs
from latentflow.training.telemetry import SampleInfo, node_cards
from latentflow.transforms.base import AppliedOp


def _open(url: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


def _apart(a: str, b: str) -> float:
    return float(np.abs(np.asarray(_open(a), np.float32) - np.asarray(_open(b), np.float32)).mean())


def _scene(path: Path, seed: int = 0) -> None:
    """A picture whose every region has its own colour, so two different crops never look alike."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cells = np.random.default_rng(seed).integers(0, 255, (8, 16, 3), np.uint8)
    Image.fromarray(cells).resize((512, 256), Image.Resampling.NEAREST).save(path)


def _graph(folder: Path, tmp_path: Path):
    nodes = [GraphNode(id="ds", type="dataset_loader", params={
                 "source_type": "local_folder", "source_uri": str(folder), "modality": "image", "guide_mode": "same_name_folder",
                 "guide_folder": str(folder / "guide")}),
             GraphNode(id="crop", type="image_crop", params={"mode": "size", "width": 128, "height": 128, "anchor": "random"}),
             GraphNode(id="bucket", type="bucket_planner", params={"target_resolutions": "64", "bucket_step": "16", "min_bucket_reso": 32,
                                                                   "no_upscale": False})]
    edges = [GraphEdge(id=f"{a}{b}{p}", source=a, source_handle=p, target=b, target_handle=p)
             for a, b in (("ds", "crop"), ("crop", "bucket")) for p in ("media", "guide")]
    plan = CompiledPlan(workflow_name="w", modality="image", execution_order=["ds", "crop", "bucket"],
                        nodes_by_id={n.id: n for n in nodes}, edges=edges)

    async def log(level: str, message: str) -> None:
        pass

    produced: dict = {}
    items = asyncio.run(collect_items(plan, lambda sub: ExecutionContext(plan=sub, workspace=tmp_path, log=log), 64, 16, outputs=produced))
    return plan, items, produced


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    for seed, name in enumerate(("a", "b", "c")):
        _scene(tmp_path / "data" / f"{name}.png", seed)
        _scene(tmp_path / "data" / "guide" / f"{name}.png", seed)  # the same picture: any other crop would show
    return tmp_path / "data"


def test_each_node_shows_its_own_output_with_the_guide_in_step(folder: Path, tmp_path: Path) -> None:
    plan, items, produced = _graph(folder, tmp_path)
    outputs = NodeOutputs(produced)
    for item in items:
        shown = outputs.pictures(item)
        assert set(shown) == {"ds", "crop", "bucket"}
        assert _open(shown["ds"]["preview_image"]).size == (240, 120)  # whole, not cropped
        assert _open(shown["crop"]["preview_image"]).size == (128, 128)
        assert _open(shown["bucket"]["preview_image"]).size == item.bucket
        for node in shown.values():
            assert _apart(node["preview_image"], node["guide_items"][0]["src"]) < 1
        assert _apart(shown["bucket"]["preview_image"], image_data_url(item.render()[0])) < 1  # what is trained


def test_an_operation_on_the_target_only_leaves_the_guide_as_it_is(folder: Path) -> None:
    grey = AppliedOp.of("image_grayscale", {"amount": 1.0}, guides=False)
    target, guides = item_pictures(Item(path=folder / "a.png", guides=(folder / "guide" / "a.png",), ops=(grey,)))
    colour = lambda url: float(np.ptp(np.asarray(_open(url), np.float32), axis=2).mean())  # noqa: E731
    assert colour(target) < 3 and colour(guides[0]["src"]) > 50


def test_the_node_card_before_training_shows_the_cropped_guide(folder: Path, tmp_path: Path) -> None:
    _, _, produced = _graph(folder, tmp_path)
    card = produced["crop"].snapshot()
    assert _apart(card["preview_image"], card["guide_items"][0]["src"]) < 1


def test_cards_use_the_outputs(folder: Path, tmp_path: Path) -> None:
    plan, items, produced = _graph(folder, tmp_path)
    outputs = NodeOutputs(produced)
    index, pictures = outputs.show(1, items[1], wait=20)
    sample = SampleInfo(name="b.png", path="b.png", caption="", thumbnail="END", latent_shape="", text_shape="")
    cards = node_cards(plan, sample, images=3, loss=0.1, grad_norm=0.1, lr=1e-4, vram_mb=1, step_ms=1.0, load_ms=0.0, stage_ms={}, outputs=pictures)
    assert index == 1 and all(cards[n]["preview_image"] == pictures[n]["preview_image"] != "END" for n in ("ds", "crop", "bucket"))
    outputs.close()


def test_a_fast_step_never_waits_and_a_broken_file_never_stops(folder: Path, tmp_path: Path) -> None:
    item = Item(path=tmp_path / "gone.png", guides=(tmp_path / "gone_guide.png",))
    outputs = NodeOutputs({"ds": NodeResult(values={"media": [item]})})
    outputs.show(0, item, wait=0)
    index, pictures = outputs.show(0, item, wait=20)
    assert index == 0 and pictures["ds"]["preview_image"] is None and pictures["ds"]["guide_items"][0]["src"] == ""
    outputs.close()


def test_a_clip_shows_the_frame_the_training_shows(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    path = tmp_path / "clip.mp4"
    with av.open(str(path), "w") as out:
        track = out.add_stream("mpeg4", rate=24)
        track.width, track.height, track.pix_fmt = 64, 64, "yuv420p"
        for n in range(60):
            for packet in track.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), n * 4, np.uint8), format="rgb24")):
                out.mux(packet)
        for packet in track.encode():
            out.mux(packet)
    clip = load_clip(path, (64, 64), 22, 24, 1.0)
    level = lambda picture: float(np.asarray(picture, np.float32).mean())  # noqa: E731
    assert abs(level(frame_at(path, 1.0 + 11 / 24)) - level(clip[11])) < 1.5
    assert abs(level(frame_at(path, 0)) - level(load_clip(path, (64, 64), 1, 24)[0])) < 1.5
    assert item_pictures(Item(path=path, start=1.0), 99.0)[0]  # past the end: the last frame
