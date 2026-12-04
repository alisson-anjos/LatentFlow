from __future__ import annotations

import asyncio
from pathlib import Path

from PIL import Image
import torch

import latentflow.nodes  # noqa: F401
from latentflow.core import GraphCompiler, GraphEdge, GraphNode, GraphPayload, NodeRegistry
from latentflow.execution import ExecutionContext, execute_graph, implemented_node_types
from latentflow.execution.gallery import build_gallery, preview_values
from latentflow.execution.nodes import models
from latentflow.execution.reuse import GraphReuse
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


def _run(tmp_path: Path, nodes: list[GraphNode], edges: list[tuple[str, str, str, str]],
         reuse: GraphReuse | None = None, scope: str = "test"):
    graph = GraphPayload(name="t", nodes=nodes, edges=[
        GraphEdge(id=f"e{i}", source=a, source_handle=ah, target=z, target_handle=zh) for i, (a, ah, z, zh) in enumerate(edges)
    ])

    async def log(level: str, message: str) -> None:
        pass

    return asyncio.run(execute_graph(ExecutionContext(plan=GraphCompiler.compile(graph), workspace=tmp_path, log=log,
                                                      reuse=reuse, reuse_scope=scope)))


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


def test_preview_collects_all_any_signal_inputs_and_actual_decodes(tmp_path: Path, monkeypatch) -> None:
    class Backend:
        vae = text_encoder = transformer = None

        def load_vae(self):
            pass

        def encode_image(self, image):
            level = image.getpixel((0, 0))[0]
            return torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4) + level

        def decode_latent(self, latent):
            return Image.new("RGB", (4, 4), (0, int(latent[0, 0, 0, 0]), 0))

    monkeypatch.setattr(models, "create_backend", lambda *args: Backend())
    for level in (40, 80):
        Image.new("RGB", (384, 384), (level, 0, 0)).save(tmp_path / f"{level}.png")
    vae = {"vae_type": "MiniMax-H3 Image VAE (24ch 16x CNN/ViT)"}
    results = _run(tmp_path, [
        GraphNode(id="ds", type="dataset_loader", params={"source_uri": str(tmp_path)}),
        GraphNode(id="enc", type="vae_encoder", params=vae),
        GraphNode(id="dec", type="vae_decoder", params=vae),
        GraphNode(id="p", type="data_preview"),
    ], [("ds", "media", "enc", "media"), ("enc", "latent", "dec", "latent"),
        ("dec", "media", "p", "comparison"), ("enc", "latent", "p", "data")])

    assert [item.render()[0].getpixel((0, 0)) for item in results["dec"].values["media"]] == [
        (0, 40, 0), (0, 80, 0),
    ]
    assert results["dec"].details["total"] == 2
    entries = results["p"].details["gallery"]
    assert [entry["kind"] for entry in entries] == ["tensor", "tensor", "image", "image"]
    assert [entry["source"] for entry in entries] == ["A · vae_encoder.latent"] * 2 + ["B · vae_decoder.media"] * 2
    assert "[1, 1, 4, 4]" in entries[0]["text"] and "torch.float32" in entries[0]["text"]
    assert entries[0]["src"] != entries[1]["src"]
    assert len(results["p"].values["passthrough"]) == 4


def test_merge_preserves_items_in_input_order(tmp_path: Path) -> None:
    results = _run(tmp_path, [
        GraphNode(id="b", type="load_text", params={"text_content": "second"}),
        GraphNode(id="a", type="load_text", params={"text_content": "first"}),
        GraphNode(id="merge", type="merge_signals"),
        GraphNode(id="probe", type="data_preview"),
    ], [("b", "text", "merge", "b"), ("a", "text", "merge", "a"), ("merge", "items", "probe", "data")])
    assert [item.caption for item in results["merge"].values["items"]] == ["first", "second"]
    assert results["probe"].details["total"] == 2


def test_preview_pages_through_mixed_values_without_dumping_tensors(tmp_path: Path) -> None:
    signal = ["a prompt", 42, {"weights": torch.ones(8, 8)}]
    pages = build_gallery([(item, "probe", False) for item in preview_values(signal)], tmp_path)
    assert [page["kind"] for page in pages] == ["text", "scalar", "json"]
    assert pages[0]["text"] == "a prompt" and pages[1]["text"] == "42"
    assert "[8, 8] · torch.float32 · cpu" in pages[2]["text"]
    assert "tensor([[" not in pages[2]["text"]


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


def test_standalone_model_reuse_invalidates_only_affected_nodes(tmp_path: Path, monkeypatch) -> None:
    calls = {"encode": 0, "decode": 0}

    class Backend:
        vae = text_encoder = transformer = None

        def load_vae(self):
            pass

        def encode_image(self, image):
            calls["encode"] += 1
            return torch.ones((1, 1, 4, 4))

        def decode_latent(self, latent):
            calls["decode"] += 1
            return Image.new("RGB", (4, 4))

    monkeypatch.setattr(models, "create_backend", lambda *args: Backend())
    source = tmp_path / "source.png"
    Image.new("RGB", (384, 384)).save(source)
    vae = {"vae_type": "MiniMax-H3 Image VAE (24ch 16x CNN/ViT)"}
    nodes = [
        GraphNode(id="src", type="load_image", params={"image_path": str(source)}),
        GraphNode(id="enc", type="vae_encoder", params=vae.copy()),
        GraphNode(id="dec", type="vae_decoder", params=vae.copy()),
    ]
    edges = [("src", "media", "enc", "media"), ("enc", "latent", "dec", "latent")]
    reuse = GraphReuse()
    first = _run(tmp_path, nodes, edges, reuse)
    nodes.append(GraphNode(id="probe", type="data_preview"))
    edges.append(("dec", "media", "probe", "data"))
    second = _run(tmp_path, nodes, edges, reuse)
    assert calls == {"encode": 1, "decode": 1}
    assert second["dec"] is first["dec"] and second["probe"].details["total"] == 1

    nodes[2].params["precision"] = "fp32"
    latest = _run(tmp_path, nodes, edges, reuse)
    assert calls == {"encode": 1, "decode": 2}

    latest["dec"].values["media"][0].path.unlink()
    _run(tmp_path, nodes, edges, reuse)
    assert calls == {"encode": 1, "decode": 3}

    Image.new("RGB", (384, 384), "red").save(source)
    _run(tmp_path, nodes, edges, reuse)
    assert calls == {"encode": 2, "decode": 4}

    _run(tmp_path, nodes, edges, reuse, scope="other tab")
    assert calls == {"encode": 3, "decode": 5}


def test_probe_guide_output_shows_references_in_target_order(tmp_path: Path) -> None:
    for folder, color in [(tmp_path, "red"), (tmp_path / "body", "blue"), (tmp_path / "face", "green")]:
        folder.mkdir(exist_ok=True)
        for name in ("b.png", "c.png"):
            Image.new("RGB", (32, 32), color).save(folder / name)
    results = _run(tmp_path, [
        GraphNode(id="ds", type="dataset_loader", params={
            "source_uri": str(tmp_path), "guide_mode": "multi_control_folders", "guide_folder": f"{tmp_path / 'body'},{tmp_path / 'face'}",
        }),
        GraphNode(id="probe", type="data_preview"),
    ], [("ds", "guide", "probe", "data")])
    pages = results["probe"].details["gallery"]
    assert [page["source"].split(" · ")[-2:] for page in pages] == [
        ["body", "b.png"], ["face", "b.png"], ["body", "c.png"], ["face", "c.png"],
    ]
    assert [item.path.name for item in results["probe"].values["passthrough"]] == ["b.png", "c.png"]


def test_cached_image_variations_are_repeatable_and_extend_the_previous_set(tmp_path: Path) -> None:
    image_path = tmp_path / "source.png"
    Image.new("RGB", (48, 32)).save(image_path)
    nodes = [
        GraphNode(id="src", type="load_image", params={"image_path": str(image_path), "caption": "source caption"}),
        GraphNode(id="aug", type="dataset_augment", params={"cached_variations": 2, "hflip_prob": 0.5}),
    ]
    edges = [("src", "media", "aug", "media")]
    first = _run(tmp_path, nodes, edges)["aug"].values["media"]
    assert len(first) == 2 and first[0].seed != first[1].seed
    assert _run(tmp_path, nodes, edges)["aug"].values["media"] == first

    nodes[1].params["cached_variations"] = 3
    extended = _run(tmp_path, nodes, edges)["aug"].values["media"]
    assert len(extended) == 3 and extended[:2] == first


def test_dataset_report_counts_assigned_spatial_and_temporal_buckets(tmp_path: Path) -> None:
    from latentflow.engine.data_pipeline import Item
    from latentflow.streams.base import StreamContext
    from latentflow.streams.dataset import Statistics

    path = tmp_path / "source.png"
    Image.new("RGB", (48, 32)).save(path)
    items = [Item(path=path, bucket=(256, 256)), Item(path=path, bucket=(256, 256)),
             Item(path=path, bucket=(512, 256), frames=9), Item(path=path)]
    outputs, report = Statistics().run({"media": items}, {}, StreamContext(tmp_path))
    assert outputs["media"] == items
    assert "2 buckets · 256×256: 2, 512×256×9f: 1" in report


def test_validation_split_keeps_all_variants_of_a_source_together(tmp_path: Path) -> None:
    from latentflow.engine.data_pipeline import Item
    from latentflow.streams.base import StreamContext
    from latentflow.streams.dataset import Split

    sources = [tmp_path / "a.png", tmp_path / "b.png"]
    items = [Item(path=path, seed=seed) for seed in range(1, 5) for path in sources]
    output, _ = Split().run({"media": items}, {"seed": 42, "validation": 0.5}, StreamContext(tmp_path))
    train_paths = {item.path for item in output["media"]}
    validation_paths = {item.path for item in output["validation"]}
    assert len(output["media"]) == len(output["validation"]) == 4
    assert train_paths.isdisjoint(validation_paths)
    assert train_paths | validation_paths == set(sources)


def test_standalone_sampler_uses_connected_backbone_lora_and_ordered_references(tmp_path: Path, monkeypatch) -> None:
    from safetensors.torch import save_file
    from latentflow.training.backends.base import TrainingBackend

    calls = []

    class Backend:
        prepare_sampling_references = TrainingBackend.prepare_sampling_references
        supports_references = prompt_sees_references = True
        owns_samples = False
        size_multiple = 16
        vae = text_encoder = transformer = None
        device = torch.device("cpu")

        def load_encoders(self):
            pass

        def release_text_encoder(self):
            pass

        def load_transformer(self, checkpointing):
            calls.append("load")
            self.transformer = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
            self.transformer[0].weight.data.zero_()

        def encode_image(self, image):
            return image.getpixel((0, 0))

        def encode_prompt(self, prompt, pictures):
            return prompt, [picture.getpixel((0, 0)) for picture in pictures]

        def sample(self, cond, negative, width, height, steps, cfg, seed, refs):
            assert cond == ("test", refs) and negative[1] == refs
            assert refs == [(255, 0, 0), (0, 0, 255)] and seed == 91
            torch.testing.assert_close(self.transformer(torch.ones(1, 2)), torch.ones(1, 2))
            return Image.new("RGB", (width, height))

    vae = tmp_path / "custom-vae.safetensors"
    vae.touch()

    def create(family, params):
        assert family == "MiniMax-H3"
        assert params["sampling_vae_path"] == str(vae)
        return Backend()

    monkeypatch.setattr(models, "create_backend", create)
    refs = [tmp_path / "body.png", tmp_path / "face.png"]
    for path, color in zip(refs, ("red", "blue")):
        Image.new("RGB", (32, 32), color).save(path)
    lora = tmp_path / "trained.safetensors"
    save_file({"diffusion_model.0.lora_down.weight": torch.ones(1, 2),
               "diffusion_model.0.lora_up.weight": torch.ones(2, 1),
               "diffusion_model.0.alpha": torch.tensor(1.0)}, str(lora))
    nodes = [
        GraphNode(id="backbone", type="dit_model", params={
            "architecture": "MiniMax-H3-Image", "model_source": "local_safetensors_or_folder",
            "local_model_path": str(tmp_path / "dit.safetensors"),
        }),
        GraphNode(id="vae_weights", type="model_file", params={"path": str(vae)}),
        GraphNode(id="sample", type="sample_generator", params={
            "inference_lora_path": str(lora), "inference_lora_strength": 0.5,
            "validation_samples": [{"prompt": "test", "refs": [str(path) for path in refs]}],
            "sample_resolution": "custom", "custom_width": 32, "custom_height": 32, "seed": 91,
        }),
        GraphNode(id="probe", type="data_preview"),
    ]
    edges = [("backbone", "model", "sample", "model"), ("sample", "media", "probe", "data"),
             ("vae_weights", "file", "sample", "vae_weights")]
    results = _run(tmp_path, nodes, edges)
    assert calls == ["load"]
    assert results["sample"].values["media"][0].guides == tuple(refs)
    assert results["probe"].details["total"] == 1
    graph = GraphPayload(nodes=nodes, edges=[
        GraphEdge(id=str(i), source=a, source_handle=ah, target=b, target_handle=bh)
        for i, (a, ah, b, bh) in enumerate(edges)
    ])
    assert not any("Noisy Latent" in issue.message for issue in GraphCompiler.validate(graph).issues)
    graph.edges.pop()
    assert any(issue.code == "inference_vae_required" for issue in GraphCompiler.validate(graph).issues)
    graph.nodes[0].params["model_source"] = "huggingface_auto"
    assert not any(issue.code == "inference_vae_required" for issue in GraphCompiler.validate(graph).issues)
    graph.edges.append(GraphEdge(id="direct", source="backbone", source_handle="prediction", target="probe", target_handle="comparison"))
    assert any("Noisy Latent" in issue.message for issue in GraphCompiler.validate(graph).issues)
