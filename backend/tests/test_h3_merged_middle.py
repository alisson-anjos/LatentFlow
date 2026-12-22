from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import latentflow.nodes  # noqa: F401
from latentflow.core.registry import NodeRegistry
from latentflow.core.types import CompiledPlan, GraphEdge, GraphNode
from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.lora import inject_lora, lora_disabled, lora_state_dict, resume_lora, save_lora
from latentflow.models.common.spatial_key import KeyFit, SpatialKey, cell_mean, merge, slope, spread
from latentflow.models.minimax_h3 import video_sequence as sequence
from latentflow.models.minimax_h3.merged_middle import MergedMiddle, MiddleRoute
from latentflow.models.minimax_h3.video_transformer import VideoConfig, VideoTransformer
from latentflow.training.backends.minimax_h3_video import MiniMaxH3VideoBackend
from latentflow.training.config import MUST_BE_WIRED, SUPPORTED_NODES, merged_middle_params, unsupported_settings
from latentflow.training.validation import base_prediction

GRID = (3, 4, 6)
KEY = {"rank": 16, "blocks": 1}


def _model(layers: int = 4) -> VideoTransformer:
    torch.manual_seed(0)
    model = VideoTransformer(VideoConfig(layers=layers, refiner_layers=1, width=64, heads=2, head_dim=128, hidden=32, text_dim=16, time_grid=9))
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.05)
    return model


def _run(model: VideoTransformer, route=None, seed: int = 1):
    torch.manual_seed(seed)
    steps, rows, cols = GRID
    plan = sequence.packed_sequence(torch.ones(5, dtype=torch.long), (steps, rows * 2, cols * 2), 3, torch.device("cpu"), [], [], None)
    return model(torch.randn(steps * rows * cols, 96), torch.randn(6, 32), torch.randn(5, 16), plan, torch.tensor([0.5]),
                 torch.zeros(plan.rows, dtype=torch.long), **({} if route is None else {"middle": route}))


def _route(module: MergedMiddle, layers: int = 4, level: float = 0.5) -> MiddleRoute:
    return MiddleRoute(module, GRID, level, *module.span(layers))


def test_cells_merge_and_spread() -> None:
    x = torch.randn(3 * 4 * 6, 8)
    cells = merge(x, GRID)
    assert cells.shape == (3 * 2 * 3, 8)
    torch.testing.assert_close(cells[0], x[[0, 1, 6, 7]].mean(0))
    torch.testing.assert_close(merge(spread(cells, GRID), GRID), cells)
    torch.testing.assert_close(merge(slope(cells, GRID), GRID), torch.zeros_like(cells), atol=1e-6, rtol=0)


def test_a_new_key_changes_nothing_and_a_trained_one_keeps_the_cell_mean() -> None:
    torch.manual_seed(0)
    key = SpatialKey(8, rank=16, blocks=2)
    fine, change = torch.randn(72, 8), torch.randn(18, 8)
    assert key(fine, change, GRID, 0.5).abs().max() == 0
    with torch.no_grad():
        for parameter in key.parameters():
            torch.nn.init.normal_(parameter, std=0.2)
    out = key(fine, change, GRID, 0.5)
    assert out.abs().max() > 0
    torch.testing.assert_close(cell_mean(out, GRID), torch.zeros_like(out), atol=1e-5, rtol=0)


def test_the_closed_form_recovers_a_linear_rule_and_generalises() -> None:
    torch.manual_seed(0)
    rule = torch.randn(8, 8)

    def pair():
        fine, change = torch.randn(72, 8), torch.randn(18, 8)
        detail = fine - cell_mean(fine, GRID)
        return fine, change, fine + spread(change, GRID) + detail @ rule

    key, fit = SpatialKey(8, rank=8, blocks=0), KeyFit(8, torch.device("cpu"))
    for _ in range(60):
        fine, change, target = pair()
        fit.add(fine, change, target, GRID)
    assert fit.solve(key, ridge=1e-4) > 0.95
    fine, change, target = pair()
    lost = target - fine - spread(change, GRID)
    assert (key(fine, change, GRID, 0.5) - lost).square().mean() < 0.1 * lost.square().mean()


def test_without_the_node_the_transformer_is_unchanged() -> None:
    model = _model()
    before = _run(model)
    module = MergedMiddle(64, 1, 1, key=KEY)
    module.enabled = False
    for a, b in zip(before, _run(model, _route(module))):
        assert torch.equal(a, b)
    outside = MergedMiddle(64, 1, 1, noise_from=0.6)
    for a, b in zip(before, _run(model, _route(outside))):
        assert torch.equal(a, b)


def test_the_middle_blocks_really_see_fewer_tokens() -> None:
    model, seen = _model(), []
    for block in model.blocks:
        block.register_forward_hook(lambda m, a, out: seen.append(out.shape[0]))
    out = _run(model, _route(MergedMiddle(64, 1, 1)))
    assert seen == [83, 29, 29, 83]  # 72 video tokens or 18, with 5 words and 6 sounds
    assert out[0].shape == (72, 96) and out[1].shape == (6, 32) and torch.isfinite(out[0]).all()


def test_an_equal_picture_inside_every_cell_needs_no_key() -> None:
    """With no detail to lose, merged blocks must return the rows to their own places."""
    model = _model()
    module = MergedMiddle(64, 1, 1)
    plan = sequence.packed_sequence(torch.ones(5, dtype=torch.long), (3, 8, 12), 3, torch.device("cpu"), [], [], None)
    x = torch.randn(plan.rows, 64)
    opened, y, rows, cos, _ = module.open(x, plan.tags, plan.positions, plan.video_rows, GRID)
    assert y.shape[0] == rows.shape[0] == cos.shape[0] == plan.rows - 72 + 18
    torch.testing.assert_close(module.close(opened, y, GRID, 0.5), x)
    assert model.config.width == 64


def test_the_key_learns_from_the_frozen_model() -> None:
    model = _model()
    module = MergedMiddle(64, 1, 1, key=KEY)
    model.merged_middle = module
    module.capture = True
    optimizer = torch.optim.Adam([p for p in module.parameters() if p.requires_grad], lr=3e-3)
    fit = KeyFit(64, torch.device("cpu"))
    with torch.no_grad():
        with lora_disabled(model):
            _run(model, _route(module), seed=0)
        _run(model, _route(module), seed=0)
    fit.add(*module.take_pair())
    fit.solve(module.key, anchor=False)  # only the size of the lost detail
    assert module.key.anchor_out.weight.abs().max() == 0
    losses = []
    for step in range(40):
        with torch.no_grad(), lora_disabled(model):
            _run(model, _route(module), seed=step % 4)
        _run(model, _route(module), seed=step % 4)
        loss = module.match_loss()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert abs(losses[0] - 1.0) < 1e-2  # a new key restores nothing
    assert sum(losses[-4:]) < 0.8 * sum(losses[:4]) and max(losses) < 1.5
    assert module.match_loss() is None  # states are used once


def test_the_key_travels_with_the_adapter(tmp_path: Path) -> None:
    def build(**kw):
        model = _model()
        inject_lora(model, [r"attn\.qkv_proj"], 4, 4, AdapterSpec.of(False))
        model.merged_middle = MergedMiddle(64, **{"first": 1, "last": 1, "key": KEY, **kw})
        return model

    model = build()
    with torch.no_grad():
        model.merged_middle.key.anchor_out.weight.fill_(0.25)
    assert "diffusion_model.merged_middle.key.anchor_out.weight" in lora_state_dict(model)
    path = tmp_path / "key.safetensors"
    save_lora(model, path)
    other = build()
    resume_lora(other, path)
    torch.testing.assert_close(other.merged_middle.key.anchor_out.weight, torch.full((64, 16), 0.25))
    with pytest.raises(RuntimeError, match="another Merged Middle"):
        resume_lora(build(last=2), path)


def _backend(**middle) -> MiniMaxH3VideoBackend:
    backend = MiniMaxH3VideoBackend({"architecture": "MiniMax-H3-Video-FL2VA"}, torch.device("cpu"))
    backend.dtype = torch.float32
    backend.transformer = _model()
    backend.merged_middle = middle
    return backend


def _conditioning():
    return {"embeds": torch.randn(5, 16), "tags": torch.ones(5, dtype=torch.long)}


def test_backend_trains_only_the_key_and_fits_it() -> None:
    backend = _backend(first_blocks=1, last_blocks=1, key={"rank": 64, "flow_blocks": 1})
    trainable = backend.add_lora(4, 4, r"attn\.qkv_proj", AdapterSpec.of(False))
    own = {id(p) for n, p in backend.transformer.merged_middle.named_parameters() if "anchor" not in n}
    assert {id(p) for p in trainable} == own and {id(p) for p in backend.transformer.parameters() if p.requires_grad} == own
    cond = _conditioning()
    pairs = [((torch.randn(1, 24, 3, 8, 12), torch.tensor([0.5]), cond), {}) for _ in range(6)]
    explained, unseen = backend.fit_spatial_key(iter(pairs), 0.03)
    assert 0.0 < explained <= 1.0 and unseen is not None and unseen <= 1.0
    backend.capture_inner_states(True)
    args, kwargs = pairs[0]
    base_prediction(backend, args, kwargs)
    backend.predict(*args, **kwargs)
    loss = backend.inner_match_loss()
    loss.backward()
    assert backend.transformer.merged_middle.key.flow_out.weight.grad is not None
    assert backend.transformer.merged_middle.key.anchor_out.weight.grad is None


def test_backend_refuses_what_cannot_work() -> None:
    args = (4, 4, r"attn\.qkv_proj", AdapterSpec.of(False))
    with pytest.raises(RuntimeError, match="nothing to train"):
        _backend(first_blocks=1, last_blocks=1).add_lora(*args)
    both = _backend(first_blocks=1, last_blocks=1, key=KEY)
    both.patch_plan = {"fine_patch": "2x2x2"}
    with pytest.raises(RuntimeError, match="does not combine"):
        both.add_lora(*args)
    with pytest.raises(ValueError, match="leave none"):
        _backend(first_blocks=2, last_blocks=2, key=KEY).add_lora(*args)


def test_other_backends_keep_the_neutral_hooks() -> None:
    from latentflow.training.backends.base import TrainingBackend

    neutral = SimpleNamespace()
    assert TrainingBackend.supports_merged_middle is False and TrainingBackend.merged_middle == {}
    assert TrainingBackend.inner_match_loss(neutral) is None and TrainingBackend.fit_spatial_key(neutral, [], 0.1) is None


def _node(node_id: str, kind: str, **params) -> GraphNode:
    return GraphNode(id=node_id, type=kind, params=params)


def test_the_nodes_are_read_from_the_graph() -> None:
    nodes = {"k": _node("k", "spatial_key", rank=64), "m": _node("m", "merged_middle", first_blocks=4), "d": _node("d", "dit_model")}
    edges = [GraphEdge(id="a", source="k", target="m", source_handle="spatial_key", target_handle="spatial_key"),
             GraphEdge(id="b", source="m", target="d", source_handle="merged_middle", target_handle="merged_middle")]
    plan = lambda e: CompiledPlan(workflow_name="t", modality="video", execution_order=list(nodes), nodes_by_id=nodes, edges=e)
    assert merged_middle_params(plan(edges)) == {"first_blocks": 4, "id": "m", "key": {"rank": 64, "id": "k"}}
    assert merged_middle_params(plan(edges[1:]))["key"] is None and merged_middle_params(plan([])) == {}
    assert {"merged_middle", "spatial_key"} <= SUPPORTED_NODES and {"merged_middle", "spatial_key"} <= set(MUST_BE_WIRED)
    specs = {s.type: s for s in NodeRegistry.list_specs()}
    assert any(p.id == "merged_middle" and not p.required for p in specs["dit_model"].inputs)
    flux = [_node("m", "merged_middle"), _node("d", "dit_model", architecture="FLUX.2-Klein-4B")]
    assert any("Merged Middle" in s for s in unsupported_settings(flux))
