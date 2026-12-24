from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from latentflow.core import NodeRegistry
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload
from latentflow.engine.data_pipeline import Item, item_size
from latentflow.streams import STREAMS
from latentflow.streams.base import StreamContext
from latentflow.transforms import OPERATIONS, AppliedOp
from latentflow.transforms.base import output_size

#: operations that need a file or a downloaded model to run
NEEDS_INPUT = {"image_color_match", "image_overlay", "image_crop_face"}


def _photo(path: Path, mode: str = "RGB", size: tuple[int, int] = (96, 64)) -> Path:
    values = np.random.default_rng(len(path.name)).integers(0, 255, (size[1], size[0], len(mode)), dtype=np.uint8)
    if mode == "RGBA":
        values[:8] = 0
    Image.fromarray(values, mode).save(path)
    return path


def _defaults(name: str, **changes) -> dict:
    return {**{p.name: p.default for p in OPERATIONS[name].params}, **changes}


@pytest.mark.parametrize("name", sorted(set(OPERATIONS) - NEEDS_INPUT))
def test_every_operation_runs_and_predicts_its_size(name: str, tmp_path: Path) -> None:
    operation = OPERATIONS[name]
    for mode in ("RGB", "RGBA"):
        image = Image.open(_photo(tmp_path / f"{mode}.png", mode))
        selects = [p for p in operation.params if p.kind == "select"]
        variants = [{}] + [{p.name: option} for p in selects for option in p.options]
        for variant in variants:
            params = _defaults(name, **variant)
            if operation.needs_prepare:
                params = operation.prepare(image, params)
            out = operation.apply(image, params, random.Random(1))
            assert out.size == operation.size(image.width, image.height, params), (name, variant, mode, out.size)
            assert out.mode in ("RGB", "RGBA")


def test_content_aware_and_file_based_operations(tmp_path: Path) -> None:
    image = Image.new("RGB", (100, 80), "white")
    image.paste("black", (20, 10, 60, 50))
    content = OPERATIONS["image_crop_content"]
    cropped = content.apply(image, content.prepare(image, _defaults("image_crop_content")), random.Random(0))
    assert cropped.size == (40, 40)
    reference = _photo(tmp_path / "ref.png")
    for name, params in (("image_color_match", {"reference": str(reference)}), ("image_overlay", {"path": str(reference), "scale": 0.5})):
        operation = OPERATIONS[name]
        assert operation.apply(image, operation.prepare(image, _defaults(name, **params)), random.Random(0)).size == image.size
    with pytest.raises(RuntimeError, match="not found"):
        OPERATIONS["image_color_match"].prepare(image, _defaults("image_color_match", reference="nope.png"))


def test_canny_finds_the_outline_of_a_square() -> None:
    image = Image.new("RGB", (64, 64), "black")
    image.paste("white", (16, 16, 48, 48))
    edges = np.asarray(OPERATIONS["image_edges"].apply(image, _defaults("image_edges"), random.Random(0)).convert("L"))
    assert edges[16:48, 14:19].max() == 255 and edges[28:36, 28:36].max() == 0 and 0.02 < (edges > 0).mean() < 0.1


def test_operations_are_lazy_ordered_and_shared_with_guides(tmp_path: Path) -> None:
    target, guide = _photo(tmp_path / "a.png"), _photo(tmp_path / "guide_a.png")
    resize = AppliedOp.of("image_resize", _defaults("image_resize", side=64, multiple=16))
    invert = AppliedOp.of("image_invert", {}, guides=False)
    flip = AppliedOp.of("image_flip", _defaults("image_flip", probability=0.5))
    item = Item(path=target, guides=(guide,), ops=(resize, invert, flip))
    assert item_size(item) == (64, 48) == item.render()[0].size and output_size(96, 64, item.ops) == (64, 48)
    shown = item.render_guides()[0]
    assert shown.size == (64, 48)  # geometry reaches the guide, the colour change does not
    assert float(np.asarray(shown, dtype=float).mean()) == pytest.approx(float(np.asarray(Image.open(guide), dtype=float).mean()), abs=4)
    assert np.array_equal(np.asarray(item.render()[0]), np.asarray(item.render()[0]))  # random draws are stable


def _items(tmp_path: Path, count: int, tag: str = "x") -> list[Item]:
    return [Item(path=_photo(tmp_path / f"{tag}{i}.png"), caption=f"tag{i}, red, blue") for i in range(count)]


def _run(name: str, streams: dict, tmp_path: Path, **changes):
    node = STREAMS[name]
    return node.run(streams, {**{p.name: p.default for p in node.params}, **changes}, StreamContext(tmp_path / "ws"))


def test_dataset_operations(tmp_path: Path) -> None:
    items = _items(tmp_path, 10)
    assert len(_run("dataset_merge", {"media": items, "b": items}, tmp_path)[0]["media"]) == 20
    assert len(_run("dataset_merge", {"media": items, "b": items}, tmp_path, unique=True)[0]["media"]) == 10
    assert len(_run("dataset_repeat", {"media": items}, tmp_path, times=3)[0]["media"]) == 30
    split = _run("dataset_split", {"media": items}, tmp_path, validation=0.2)[0]
    assert len(split["media"]) == 8 and len(split["validation"]) == 2 and not set(map(id, split["media"])) & set(map(id, split["validation"]))
    assert len(_run("dataset_sample", {"media": items}, tmp_path, mode="every_nth", step=3)[0]["media"]) == 4
    assert "10 items" in _run("dataset_stats", {"media": items}, tmp_path)[1]
    edged = [Item(path=i.path, ops=(AppliedOp.of("image_edges", _defaults("image_edges")),)) for i in items]
    pairs = _run("dataset_pair", {"media": items, "guide": edged}, tmp_path)[0]["media"]
    assert pairs[0].guides[0] != pairs[0].path and pairs[0].guides[0].is_file()  # the edited guide became a file
    assert len(pairs[0].render_guides()) == 1


def test_caption_operations(tmp_path: Path) -> None:
    items = _items(tmp_path, 3)
    first = lambda name, **p: _run(name, {"media": items}, tmp_path, **p)[0]["media"][0].caption
    assert first("caption_affix", prefix="ohwx") == "ohwx, tag0, red, blue"
    assert first("caption_replace", find="RED", replacement="green") == "tag0, green, blue"
    assert first("caption_replace", find=r"tag(\d)", replacement=r"item \1", regex=True) == "item 0, red, blue"
    assert first("caption_template", template="{index}: {caption} ({filename})") == "1: tag0, red, blue (x0)"
    assert first("caption_clean", max_words=2, lowercase=True) == "tag0, red,"
    assert first("caption_shuffle", keep_first=1).startswith("tag0")
    assert len(_run("caption_filter", {"media": items}, tmp_path, contains="tag1", action="remove")[0]["media"]) == 2
    combined = _run("caption_combine", {"media": items, "other": items}, tmp_path, separator=" | ")[0]["media"][0]
    assert combined.caption.count("|") == 1


def test_sheets_generators_and_video_trim(tmp_path: Path) -> None:
    made = _run("create_image", {}, tmp_path, kind="checkerboard", width=64, height=64, count=3)[0]["media"]
    assert len(made) == 3 and Image.open(made[0].path).size == (64, 64)
    tiles = _run("sheet_split", {"media": made}, tmp_path, rows=2, columns=2)[0]["media"]
    assert len(tiles) == 12 and Image.open(tiles[0].path).size == (32, 32)
    sheets = _run("sheet_merge", {"media": tiles}, tmp_path, per_sheet=4, columns=2, tile=32, gap=0)[0]["media"]
    assert len(sheets) == 3 and Image.open(sheets[0].path).size == (64, 64)
    pairs = _run("images_combine", {"media": made, "b": made}, tmp_path, mode="side_by_side")[0]["media"]
    assert Image.open(pairs[0].path).size == (128, 64)
    import av

    with av.open(str(tmp_path / "v.mp4"), "w") as container:
        out = container.add_stream("mpeg4", rate=16)
        out.width, out.height, out.pix_fmt = 64, 64, "yuv420p"
        for i in range(64):
            for packet in out.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), i * 3, dtype=np.uint8), format="rgb24")):
                container.mux(packet)
        for packet in out.encode():
            container.mux(packet)
    cut = _run("video_trim", {"media": [Item(path=tmp_path / "v.mp4")]}, tmp_path, start=1.0, duration=2.0, fps=8)[0]["media"][0]
    from latentflow.engine.video import load_clip

    frames = load_clip(cut.path, (64, 64), cut.frames, cut.fps, cut.start, cut.operated)
    assert cut.frames == 9 and np.asarray(frames[0]).mean() > 35  # starts one second in


def test_each_operation_has_a_node_and_a_graph_runs(tmp_path: Path) -> None:
    import asyncio

    from latentflow.core import GraphCompiler
    from latentflow.execution import ExecutionContext, execute_graph

    for name in [*OPERATIONS, *STREAMS]:
        assert NodeRegistry.get(name) is not None, name
    nodes = [GraphNode(id="make", type="create_image", params={"width": 128, "height": 96, "count": 2, "caption": "plain"}),
             GraphNode(id="crop", type="image_crop", params={"aspect": "1:1"}),
             GraphNode(id="trigger", type="caption_affix", params={"prefix": "ohwx"})]
    edges = [GraphEdge(id="a", source="make", source_handle="media", target="crop", target_handle="media"),
             GraphEdge(id="b", source="crop", source_handle="media", target="trigger", target_handle="media")]
    plan = GraphCompiler.compile(GraphPayload(name="t", nodes=nodes, edges=edges))

    async def quiet(level: str, message: str) -> None:
        pass

    results = asyncio.run(execute_graph(ExecutionContext(plan=plan, workspace=tmp_path, log=quiet, should_stop=lambda: False)))
    final = results["trigger"].values["media"]
    assert final[0].caption == "ohwx, plain" and final[0].render()[0].size == (96, 96)


def test_a_random_crop_is_the_same_for_a_clip_and_its_guide_and_differs_between_clips() -> None:
    import numpy as np
    from PIL import Image

    from latentflow.transforms.base import OPERATIONS, AppliedOp, apply_ops

    picture = Image.fromarray(np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8))
    op = AppliedOp.of("image_crop", {p.name: p.default for p in OPERATIONS["image_crop"].params} | {"mode": "size", "width": 96, "height": 64, "anchor": "random"}, True)
    cut = lambda seed, **k: np.asarray(apply_ops(picture, [op], seed, **k))  # noqa: E731
    assert cut(5).shape == (64, 96, 3)
    assert (cut(5) == cut(5, frame=9)).all() and (cut(5) == cut(5, guides=True)).all()
    assert len({cut(seed).tobytes() for seed in range(6)}) > 1
