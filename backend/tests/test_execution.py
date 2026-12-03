from __future__ import annotations

import asyncio
from pathlib import Path

from PIL import Image

import latentflow.nodes  # noqa: F401
from latentflow.core import GraphCompiler, GraphEdge, GraphNode, GraphPayload, NodeRegistry
from latentflow.execution import ExecutionContext, execute_graph, implemented_node_types
from latentflow.engine.image_quality import psnr, ssim

# Nodes that cannot execute outside a (not yet existing) training backend.
# Remove an entry only together with a real implementation.
PENDING = {
    # executed by their own engines (training loop, Plato's Key calibration), not by the graph pass
    "trainer_engine", "platos_key",
}


def test_every_node_is_implemented_or_declared_pending() -> None:
    all_types = {spec.type for spec in NodeRegistry.list_specs()}
    assert all_types - implemented_node_types() == PENDING
    assert not implemented_node_types() - all_types


def _run(tmp_path: Path, nodes: list[GraphNode], edges: list[tuple[str, str, str, str]]):
    graph = GraphPayload(name="t", nodes=nodes, edges=[
        GraphEdge(id=f"e{i}", source=a, source_handle=ah, target=z, target_handle=zh) for i, (a, ah, z, zh) in enumerate(edges)
    ])

    async def log(level: str, message: str) -> None:
        pass

    return asyncio.run(execute_graph(ExecutionContext(plan=GraphCompiler.compile(graph), workspace=tmp_path, log=log)))


def test_augmented_stream_is_what_gets_previewed_and_saved(tmp_path: Path) -> None:
    source = Image.new("RGB", (64, 32), (255, 0, 0))
    source.paste((0, 0, 255), (32, 0, 64, 32))
    source.save(tmp_path / "half.png")
    results = _run(tmp_path, [
        GraphNode(id="src", type="load_image", params={"image_path": str(tmp_path / "half.png")}),
        GraphNode(id="aug", type="dataset_augment", params={"hflip_prob": 1.0, "color_jitter": 0.0}),
        GraphNode(id="save", type="save_to_disk", params={"output_dir": str(tmp_path / "out"), "image_ext": "png"}),
        GraphNode(id="cmp", type="image_metrics", params={}),
    ], [("src", "media", "aug", "media"), ("aug", "media", "save", "media"),
        ("src", "media", "cmp", "reference"), ("aug", "media", "cmp", "generated")])
    saved = next((tmp_path / "out").glob("*.png"))
    assert Image.open(saved).convert("RGB").getpixel((2, 2)) == (0, 0, 255)
    assert results["cmp"].values["metrics"]["ssim"] < 0.99


def test_image_quality_metrics_on_known_inputs() -> None:
    a = Image.effect_noise((64, 64), 50).convert("RGB")
    assert psnr(a, a) == 100.0 and ssim(a, a) > 0.999
    assert ssim(a, Image.new("RGB", (64, 64))) < 0.2


def test_data_preview_exposes_every_item(tmp_path: Path) -> None:
    for i in range(7):
        Image.new("RGB", (32, 32), (i * 30, 0, 0)).save(tmp_path / f"{i}.png")
        (tmp_path / f"{i}.txt").write_text(f"caption {i}")
    results = _run(tmp_path, [
        GraphNode(id="ds", type="dataset_loader", params={"source_uri": str(tmp_path)}),
        GraphNode(id="p", type="data_preview"),
    ], [("ds", "media", "p", "data")])
    gallery = results["p"].details["gallery"]
    assert [e["caption"] for e in gallery] == [f"caption {i}" for i in range(7)]
    assert results["p"].details["total"] == 7


def test_dataset_loader_preview_keeps_target_and_inputs_in_order(tmp_path: Path) -> None:
    for folder, color in [(tmp_path, "red"), (tmp_path / "ref_1", "blue"), (tmp_path / "ref_2", "green")]:
        folder.mkdir(exist_ok=True)
        Image.new("RGB", (32, 32), color).save(folder / "sample.png")
    node = GraphNode(id="ds", type="dataset_loader", params={
        "source_uri": str(tmp_path), "guide_mode": "multi_control_folders",
    })
    snapshot = _run(tmp_path, [node], [])["ds"].snapshot()
    inputs = snapshot["guide_items"]
    assert [entry["label"] for entry in inputs] == ["Input 1", "Input 2"]
    assert len({snapshot["preview_image"], *(entry["src"] for entry in inputs)}) == 3


def test_runtime_nodes_do_real_work(tmp_path: Path) -> None:
    events: list[dict] = []
    graph = GraphPayload(name="alerts", nodes=[
        GraphNode(id="opt", type="optimizer", params={"optimizer_type": "AdamW", "learning_rate": 1e-3}),
        GraphNode(id="sync", type="checkpoint_sync", params={"provider": "local_copy", "local_backup_dir": str(tmp_path / "bk")}),
        GraphNode(id="al", type="trigger_alert", params={"action_type": "sound_chime", "custom_message": "hello"}),
    ], edges=[])

    async def log(level: str, message: str) -> None:
        pass

    async def event(payload: dict) -> None:
        events.append(payload)

    ctx = ExecutionContext(plan=GraphCompiler.compile(graph), workspace=tmp_path, log=log, on_event=event)
    results = asyncio.run(execute_graph(ctx))
    assert events and events[0]["message"] == "hello"
    assert (tmp_path / "bk").is_dir()
    assert "AdamW" in results["opt"].value
