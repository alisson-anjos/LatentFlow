from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import latentflow.nodes  # noqa: F401
from latentflow.core import GraphCompiler, GraphNode, GraphPayload
from latentflow.engine.data_pipeline import Item
from latentflow.engine.masks import coverage, render_mask
from latentflow.execution import ExecutionContext
from latentflow.training.data import collect_items
from latentflow.training.masked_loss import MaskedLoss
from latentflow.transforms.base import AppliedOp

TEMPLATE = Path(__file__).resolve().parents[2] / "templates" / "01_h3_image_lora.json"


def _left_half(path: Path, size=(64, 32)) -> None:
    mask = Image.new("L", size, 0)
    mask.paste(255, (0, 0, size[0] // 2, size[1]))
    mask.save(path)


def test_a_mask_follows_the_geometry_of_its_picture(tmp_path: Path) -> None:
    Image.new("RGB", (64, 32), "red").save(tmp_path / "a.png")
    _left_half(tmp_path / "m.png")
    item = Item(path=tmp_path / "a.png", mask=tmp_path / "m.png", bucket=(32, 16),
                ops=(AppliedOp.of("image_flip", {"direction": "horizontal", "probability": 1.0}),))
    mask = np.asarray(render_mask(item))
    assert mask.shape == (16, 32)
    assert mask[:, -4:].min() > 200 and mask[:, :4].max() < 50  # flipped: the white half is now on the right
    assert abs(coverage(render_mask(item)) - 0.5) < 0.05


def test_colour_steps_do_not_touch_the_mask(tmp_path: Path) -> None:
    Image.new("RGB", (64, 32), "red").save(tmp_path / "a.png")
    _left_half(tmp_path / "m.png", (128, 64))  # another size is fitted to the picture first
    item = Item(path=tmp_path / "a.png", mask=tmp_path / "m.png", ops=(AppliedOp.of("image_grayscale", {}),),
                augment={"color_jitter": 0.5}, seed=3)
    mask = np.asarray(render_mask(item))
    assert mask.shape == (32, 64) and mask[:, :28].min() == 255 and mask[:, 36:].max() == 0  # no jitter, no grey shift


def test_the_alpha_channel_is_a_mask(tmp_path: Path) -> None:
    picture = Image.new("RGBA", (32, 32), (255, 0, 0, 0))
    picture.paste((255, 0, 0, 255), (0, 0, 32, 8))
    picture.save(tmp_path / "a.png")
    mask = render_mask(Item(path=tmp_path / "a.png", mask=tmp_path / "a.png"))
    assert abs(coverage(mask) - 0.25) < 0.01


def test_palette_png_transparency_is_a_mask(tmp_path: Path) -> None:
    path = tmp_path / "palette.png"
    picture = Image.new("P", (32, 32), 0)
    picture.putpalette([0, 0, 0, 255, 0, 0])
    picture.paste(1, (0, 0, 32, 8))
    picture.save(path, transparency=0)

    mask = render_mask(Item(path=path, mask=path))
    assert mask is not None
    assert coverage(mask) == 0.25


def test_weights_reach_the_latent_grid() -> None:
    mask = Image.new("L", (64, 64), 0)
    mask.paste(255, (0, 0, 32, 64))
    weights = MaskedLoss(unmasked_weight=0.1).weights(mask, (1, 16, 8, 8))
    assert weights.shape == (1, 1, 8, 8)
    assert torch.allclose(weights[..., :4], torch.ones(1)) and torch.allclose(weights[..., 4:], torch.full((1,), 0.1))
    assert MaskedLoss(invert=True).weights(mask, (1, 16, 3, 8, 8)).shape == (1, 1, 1, 8, 8)
    assert float(MaskedLoss(invert=True).weights(mask, (1, 4, 8, 8))[..., 0, 0]) == 0.0


def test_the_formula_sees_the_mask_weighted_error() -> None:
    pred, target = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
    weights = torch.rand(1, 1, 8, 8)
    moved, scale = MaskedLoss().view(pred, target, weights)
    expected = (weights * (pred - target) ** 2).mean()
    assert torch.allclose(((moved - target) ** 2).mean(), expected, atol=1e-6) and scale == 1.0
    _, scale = MaskedLoss(normalize_area=True).view(pred, target, torch.full((1, 1, 8, 8), 0.25))
    assert abs(scale - 4.0) < 1e-6


def test_the_loader_pairs_masks_and_hides_their_folder(tmp_path: Path) -> None:
    (tmp_path / "masks").mkdir()
    for name in ("a", "b"):
        Image.new("RGB", (256, 256), "blue").save(tmp_path / f"{name}.png")
    _left_half(tmp_path / "masks" / "a_mask.png", (256, 256))
    plan = GraphCompiler.compile(GraphPayload(name="t", nodes=[GraphNode(id="ds", type="dataset_loader", params={
        "source_type": "local_folder", "source_uri": str(tmp_path), "modality": "image", "mask_source": "mask_folder"})], edges=[]))

    async def log(level: str, message: str) -> None:
        pass

    items = asyncio.run(collect_items(plan, lambda sub: ExecutionContext(plan=sub, workspace=tmp_path, log=log), 256, 16))
    assert sorted(i.path.name for i in items) == ["a.png", "b.png"]  # the mask is not a training picture
    found = {i.path.name: i.mask for i in items}
    assert found["a.png"] == tmp_path / "masks" / "a_mask.png" and found["b.png"] is None


def _template() -> dict:
    from latentflow.assistant.tools import workflows

    data = json.loads(TEMPLATE.read_text())
    return workflows._graph(data["name"], data["nodes"], data["edges"])


def test_the_graph_check_wants_both_halves() -> None:
    graph = _template()
    graph["nodes"] = [*graph["nodes"], {"id": "mask", "type": "masked_loss", "params": {}}]
    graph["edges"] = [e for e in graph["edges"] if not (e["source"] == "loss_h3" and e["target"] == "tr_h3")]
    graph["edges"] += [{"id": "m1", "source": "loss_h3", "source_handle": "loss", "target": "mask", "target_handle": "loss"},
                       {"id": "m2", "source": "mask", "source_handle": "loss", "target": "tr_h3", "target_handle": "loss"}]
    codes = {i.code for i in GraphCompiler.validate(GraphPayload(**graph)).issues}
    assert "masked_loss_without_masks" in codes
    loader = next(n for n in graph["nodes"] if n["type"] == "dataset_loader")
    loader["params"] = {**loader.get("params", {}), "mask_source": "alpha_channel"}
    codes = {i.code for i in GraphCompiler.validate(GraphPayload(**graph)).issues}
    assert not {"masked_loss_without_masks", "masks_unused"} & codes
    plain = _template()
    next(n for n in plain["nodes"] if n["type"] == "dataset_loader").setdefault("params", {})["mask_source"] = "alpha_channel"
    assert "masks_unused" in {i.code for i in GraphCompiler.validate(GraphPayload(**plain)).issues}


def test_a_training_adapter_hook_runs_under_lokr_and_loha() -> None:
    from latentflow.models.common.adapters import AdapterSpec

    for kind, allowed in (("LoRA", True), ("LoKr", True), ("LoHa", True), ("GLoRA", True), ("Full (diff)", True),
                          ("DoRA", False), ("OFT", False)):
        spec = AdapterSpec.from_params({"adapter_type": kind})
        assert spec.runs_base_layer is allowed, kind
        if not allowed:
            continue
        base = torch.nn.Linear(16, 16)
        calls = []
        base.register_forward_hook(lambda module, inputs, output: calls.append(1))
        spec.build(base, 4, 4.0, torch.device("cpu"))(torch.randn(2, 16))
        assert calls, kind
    assert not AdapterSpec.from_params({"adapter_type": "LoKr", "weight_decompose": True}).runs_base_layer


def test_no_gradient_reaches_the_ignored_pixels() -> None:
    from latentflow.core.loss_parser import compile_loss_expression

    loss_fn = compile_loss_expression("0.85 * mse(pred, target) + 0.15 * charbonnier(pred, target)", backend="torch")
    mask = Image.new("L", (64, 64), 0)
    mask.paste(255, (0, 0, 32, 64))
    weights = MaskedLoss().weights(mask, (1, 4, 8, 8))
    pred = torch.randn(1, 4, 8, 8, requires_grad=True)
    target = torch.randn(1, 4, 8, 8)
    seen, scale = MaskedLoss().view(pred, target, weights)
    (loss_fn(pred=seen, target=target, noise=target, latent=target, weight=1.0, step=1) * scale).backward()
    assert pred.grad[..., 4:].abs().max() == 0 and pred.grad[..., :4].abs().min() > 0


def test_a_baked_pair_target_keeps_its_mask_aligned(tmp_path: Path) -> None:
    from latentflow.streams.dataset import materialise

    Image.new("RGB", (64, 32), "red").save(tmp_path / "a.png")
    _left_half(tmp_path / "m.png")
    item = Item(path=tmp_path / "a.png", mask=tmp_path / "m.png",
                ops=(AppliedOp.of("image_flip", {"direction": "horizontal", "probability": 1.0}),))
    (tmp_path / "out").mkdir()  # the Pair Builder makes it first
    baked = materialise(item, tmp_path / "out", 0)
    assert baked.ops == () and baked.mask != item.mask
    mask = np.asarray(render_mask(baked))
    assert mask[:, -4:].min() > 200 and mask[:, :4].max() < 50  # the flip is in the baked mask, applied once


def test_reference_and_mask_folders_are_not_counted_as_targets(tmp_path: Path) -> None:
    from latentflow.engine.dataset_stream import resolve_dataset_selection
    from latentflow.engine.masks import non_target_folders

    for folder in ("masks", "control_1"):
        (tmp_path / folder).mkdir()
        Image.new("L", (8, 8)).save(tmp_path / folder / "a.png")
    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    params = {"source_type": "local_folder", "source_uri": str(tmp_path), "modality": "image",
              "mask_source": "mask_folder", "guide_mode": "same_name_folder"}
    hidden = non_target_folders(params, Path, tmp_path)
    assert {f.name for f in hidden} == {"masks", "control_1"}
    selection = resolve_dataset_selection("count", {**params, "exclude_folders": [str(f) for f in hidden]})
    assert [f.name for f in selection.files] == ["a.png"] and selection.total_in_folder == 1
