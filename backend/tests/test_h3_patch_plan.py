from __future__ import annotations

from pathlib import Path

import pytest
import torch

import latentflow.nodes  # noqa: F401
from latentflow.core.registry import NodeRegistry
from latentflow.core.types import CompiledPlan, GraphEdge, GraphNode
from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.lora import inject_lora, lora_disabled, lora_state_dict, resume_lora, save_lora
from latentflow.models.minimax_h3 import video_sequence as sequence
from latentflow.models.minimax_h3.video_patches import FlexPatch, Route, plan_groups, temporal_groups
from latentflow.models.minimax_h3.video_transformer import VideoConfig, VideoTransformer
from latentflow.training.config import MUST_BE_WIRED, SUPPORTED_NODES, patch_plan_params


def _tiny() -> VideoTransformer:
    torch.manual_seed(0)
    model = VideoTransformer(VideoConfig(layers=1, refiner_layers=1, width=64, heads=2, head_dim=128, hidden=32, text_dim=16, time_grid=9))
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.02)
    return model


def _flex(model: VideoTransformer, fine: str = "2x2x2", coarse: str = "none", **kw) -> FlexPatch:
    flex = FlexPatch(model.config.width, fine, coarse, **kw)
    flex.init_from(model.video_patch_proj, model.final_layer.video_out)
    model.flex_patch = flex
    return flex


def test_steps_pair_inside_vae_blocks_only() -> None:
    # 22 frames -> 7 latent steps: blocks [0..4] and [5, 6]; the first step of a block and a lone step stay single
    assert temporal_groups(7, True) == [[0], [1, 2], [3, 4], [5], [6]]
    assert temporal_groups(7, False) == [[k] for k in range(7)]
    groups = plan_groups(7, 4, 6, "2x2x2")
    assert groups.keys == ["1x2x2", "2x2x2"] and groups.native_rows == 7 * 2 * 3
    assert groups.tokens == 3 * 6 + 2 * 6  # three single steps and two pairs of 2 x 3 patches


def test_split_join_and_positions_cover_every_native_row_once() -> None:
    for size in ("1x2x2", "2x2x2", "1x4x4", "2x4x4"):
        groups = plan_groups(7, 8, 4, size)
        rows = torch.randn(groups.native_rows, 96)
        torch.testing.assert_close(groups.join(groups.split(rows)), rows)
        covered = torch.cat([i.reshape(-1) for i in groups.index]).sort().values
        assert torch.equal(covered, torch.arange(groups.native_rows))
    groups = plan_groups(2, 4, 4, "1x4x4")
    native = torch.arange(groups.native_rows * 3, dtype=torch.float64).reshape(-1, 3)
    torch.testing.assert_close(groups.positions(native)[0], native[groups.index[0][0]].mean(0))


def test_large_spatial_patches_need_matching_sides() -> None:
    with pytest.raises(ValueError, match="multiples of 64"):
        plan_groups(2, 6, 4, "1x4x4")


def test_coarse_tokens_start_as_the_native_model_on_a_blurred_input() -> None:
    model = _tiny()
    flex = _flex(model, "2x2x2", "2x4x4")
    native_in, native_out = model.video_patch_proj, model.final_layer.video_out
    groups = plan_groups(3, 4, 4, "2x4x4")  # steps [0] and [1, 2]
    rows = torch.randn(groups.native_rows, 96)
    embedded = flex.embed(groups.split(rows), groups, native_in)
    expected = torch.cat([native_in(rows[i]).mean(1) for i in groups.index])
    torch.testing.assert_close(embedded, expected, rtol=1e-5, atol=1e-5)
    hidden = torch.randn(groups.tokens, model.config.width)
    out = flex.project(hidden, groups, native_out)
    start = 0
    for index in groups.index:
        per_token = native_out(hidden[start:start + index.shape[0]])
        for part in range(index.shape[1]):
            torch.testing.assert_close(out[index[:, part]], per_token, rtol=1e-5, atol=1e-5)
        start += index.shape[0]


def test_the_plan_switches_size_with_the_noise_level() -> None:
    model = _tiny()
    flex = _flex(model, "2x2x2", "1x4x4", coarse_from=0.6)
    assert flex.size_for(0.9) == "1x4x4" and flex.size_for(0.3) == "2x2x2"
    assert flex.names == ["1x4x4", "2x2x2"]  # 1x2x2 is the model's own projection
    assert _flex(_tiny(), "1x2x2").changes_anything is False
    assert flex.groups(3, 4, 4, 0.3).keys == ["1x2x2", "2x2x2"] and flex.groups(3, 4, 4, 0.9).keys == ["1x4x4"]


def test_transformer_runs_the_generated_video_in_coarse_tokens() -> None:
    model = _tiny()
    flex = _flex(model, "2x2x2")
    size = (3, 4, 4)
    groups = flex.groups(*size, 0.5)
    plan = sequence.packed_sequence(torch.ones(2, dtype=torch.long), size, 3, torch.device("cpu"), [sequence.Guide(0, 1)], groups=groups)
    native = sequence.packed_sequence(torch.ones(2, dtype=torch.long), size, 3, torch.device("cpu"), [sequence.Guide(0, 1)])
    assert plan.video_conditions == native.video_conditions == 4
    assert plan.video_rows.numel() == 4 + groups.tokens < native.video_rows.numel()
    generated = torch.randn(groups.native_rows, 96)
    route = Route(flex, groups, groups.split(generated), 0.5)
    video, sound = model(torch.randn(4, 96), torch.randn(plan.audio_rows.numel(), 32), torch.randn(2, 16), plan,
                         torch.tensor([0.5]), torch.zeros(plan.rows, dtype=torch.long), patches=route)
    assert video.shape == (groups.native_rows, 96) and sound.shape == (6, 32)
    video.square().mean().backward()
    assert flex.proj_in["2x2x2"].weight.grad is not None and flex.proj_out["2x2x2"].weight.grad is not None
    assert flex.skip_alpha["2x2x2"].grad is not None


def test_wiener_skip_removes_independent_subpatch_noise_over_euler_schedule() -> None:
    torch.manual_seed(0)
    model = _tiny()
    flex = _flex(model, "2x2x2")
    with torch.no_grad():
        flex.proj_out["2x2x2"].weight.zero_()
        flex.proj_out["2x2x2"].bias.zero_()
    groups = plan_groups(3, 4, 4, "2x2x2")  # steps [0] and [1, 2]
    rows = torch.randn(groups.native_rows, 96)
    idx_paired = groups.index[groups.keys.index("2x2x2")]
    init_var = (rows[idx_paired[:, 0]] - rows[idx_paired[:, 1]]).var().item()
    hidden = torch.zeros(groups.tokens, model.config.width)
    base = torch.linspace(1.0, 0.0, 9)
    levels = (12.0 * base / (1.0 + 11.0 * base)).tolist()
    for i in range(8):
        s = levels[i]
        pred_to_data = flex.project(hidden, groups, model.final_layer.video_out, groups.split(rows), s)
        rows = rows + (levels[i + 1] - s) * (-pred_to_data)
    final_var = (rows[idx_paired[:, 0]] - rows[idx_paired[:, 1]]).var().item()
    assert final_var / init_var < 0.01

    # Equal sub-parts produce zero delta, and extreme levels remain finite
    equal_rows = rows.clone()
    equal_rows[idx_paired[:, 1]] = equal_rows[idx_paired[:, 0]]
    for lvl in (0.0, 1.0):
        out = flex.project(hidden, groups, model.final_layer.video_out, groups.split(equal_rows), lvl)
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out[idx_paired[:, 0]], out[idx_paired[:, 1]], rtol=1e-5, atol=1e-5)


def test_load_adapter_state_accepts_legacy_checkpoint_without_skip_alpha(tmp_path: Path) -> None:
    from safetensors.torch import load_file, save_file

    model = _tiny()
    inject_lora(model, [r"attn\.qkv_proj"], 4, 4, AdapterSpec.of(False))
    _flex(model, "2x2x2")
    path = tmp_path / "legacy_plan.safetensors"
    save_lora(model, path)
    state = {k: v for k, v in load_file(str(path)).items() if "skip_alpha." not in k}
    legacy = tmp_path / "legacy_no_skip.safetensors"
    save_file(state, str(legacy))

    restored_model = _tiny()
    inject_lora(restored_model, [r"attn\.qkv_proj"], 4, 4, AdapterSpec.of(False))
    restored = _flex(restored_model, "2x2x2")
    resume_lora(restored_model, legacy)
    assert torch.isfinite(restored.skip_alpha["2x2x2"]).all()


def test_patch_plan_travels_with_the_adapter(tmp_path: Path) -> None:
    model = _tiny()
    inject_lora(model, [r"attn\.qkv_proj"], 4, 4, AdapterSpec.of(False))
    flex = _flex(model, "2x2x2", "2x4x4")
    with lora_disabled(model):
        assert flex.enabled is False
    assert flex.enabled is True
    state = lora_state_dict(model)
    assert "diffusion_model.flex_patch.proj_in.2x2x2.weight" in state and "diffusion_model.flex_patch.config" in state
    with torch.no_grad():
        flex.level["2x2x2"].fill_(0.5)
    path = tmp_path / "plan.safetensors"
    save_lora(model, path)

    other = _tiny()
    inject_lora(other, [r"attn\.qkv_proj"], 4, 4, AdapterSpec.of(False))
    restored = _flex(other, "2x2x2", "2x4x4")
    resume_lora(other, path)
    torch.testing.assert_close(restored.level["2x2x2"], torch.full((64,), 0.5))

    mismatched = _tiny()
    inject_lora(mismatched, [r"attn\.qkv_proj"], 4, 4, AdapterSpec.of(False))
    _flex(mismatched, "2x2x2")
    with pytest.raises(RuntimeError, match="another Patch Plan"):
        resume_lora(mismatched, path)


def test_a_plain_lora_warm_starts_a_patch_plan(tmp_path: Path) -> None:
    model = _tiny()
    inject_lora(model, [r"attn\.qkv_proj"], 4, 4, AdapterSpec.of(False))
    path = tmp_path / "plain.safetensors"
    save_lora(model, path)
    other = _tiny()
    inject_lora(other, [r"attn\.qkv_proj"], 4, 4, AdapterSpec.of(False))
    flex = _flex(other, "2x2x2")
    before = flex.proj_in["2x2x2"].weight.clone()
    resume_lora(other, path)
    torch.testing.assert_close(flex.proj_in["2x2x2"].weight, before)


def _node(node_id: str, kind: str, **params) -> GraphNode:
    return GraphNode(id=node_id, type=kind, params=params)


def test_the_patch_plan_wired_into_the_model_is_read() -> None:
    nodes = {"p": _node("p", "patch_plan", fine_patch="2x2x2"), "m": _node("m", "dit_model")}
    edge = GraphEdge(id="e", source="p", target="m", source_handle="patch_plan", target_handle="patch_plan")
    plan = CompiledPlan(workflow_name="t", modality="video", execution_order=["p", "m"], nodes_by_id=nodes, edges=[edge])
    assert patch_plan_params(plan) == {"fine_patch": "2x2x2"}
    assert patch_plan_params(CompiledPlan(workflow_name="t", modality="video", execution_order=["p", "m"], nodes_by_id=nodes, edges=[])) == {}
    assert {"patch_plan", "base_distillation"} <= SUPPORTED_NODES and {"patch_plan", "base_distillation"} <= set(MUST_BE_WIRED)


def test_new_nodes_are_registered_with_the_model_port() -> None:
    specs = {s.type: s for s in NodeRegistry.list_specs()}
    assert specs["patch_plan"].outputs[0].port_type == "PATCH_PLAN"
    assert any(p.id == "patch_plan" and p.port_type == "PATCH_PLAN" for p in specs["dit_model"].inputs)
    assert {p.name for p in specs["base_distillation"].params} == {"weight", "data_weight"}


def test_a_patch_plan_on_another_model_is_refused_before_training() -> None:
    from latentflow.training.config import unsupported_settings

    flux = [_node("p", "patch_plan"), _node("m", "dit_model", architecture="FLUX.2-Klein-4B")]
    h3 = [_node("p", "patch_plan"), _node("m", "dit_model", architecture="MiniMax-H3-Video-Ref2VA")]
    assert any("Patch Plan" in s for s in unsupported_settings(flux))
    assert not any("Patch Plan" in s for s in unsupported_settings(h3))


def test_ref2va_text_without_guides_keeps_edit_mode_strict(monkeypatch):
    from types import SimpleNamespace
    from latentflow.training.backends import minimax_h3_video as h3

    model = h3.MiniMaxH3VideoBackend({"architecture": "MiniMax-H3-Video-Ref2VA", "is_edit_training": False}, torch.device("cpu"))
    monkeypatch.setattr(h3, "load_clip", lambda *args: ["frame"])
    monkeypatch.setattr(model, "encode_frames", lambda frames: torch.zeros(1))
    monkeypatch.setattr(model, "_sound", lambda *args: torch.zeros(1))
    monkeypatch.setattr(model, "_prompt", lambda segments: {"segments": segments})
    item = SimpleNamespace(path=Path("clip.mp4"), fps=24, frames=39, bucket=(512, 512), start=0,
                           video_transform=lambda: None, guides=[], muted=True)
    _, cond, refs, _ = model.encode_item(item, "a river")
    assert cond["segments"] == ["a river"] and refs == [] and not cond["audio_supervised"]
    model.params["is_edit_training"] = True
    with pytest.raises(RuntimeError, match="needs references"):
        model.encode_item(item, "a river")


def test_video_validation_sample_emits_video_url(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace
    from PIL import Image
    from latentflow.training import trainer as tr

    events = []
    fake_backend = SimpleNamespace(
        last_video=[Image.new("RGB", (16, 16))],
        sample=lambda *args: Image.new("RGB", (16, 16)),
        save_video=lambda path: Path(path).write_bytes(b"mp4"),
    )
    run = tr.TrainingRun.__new__(tr.TrainingRun)
    run.backend = fake_backend
    run.config = SimpleNamespace(
        output_dir=tmp_path / "run",
        sampler={"sample_resolution": "512x512", "inference_steps": 4, "cfg_scale": 1.0, "seed": 7},
    )
    run.session = SimpleNamespace(tab_id="t", run_id="r", samples=[])
    run.sample_references = [[]]
    run.stages = SimpleNamespace(enter=lambda *a, **k: None)

    async def broadcast(ev):
        events.append(ev)

    async def log(msg):
        pass

    run.broadcast = broadcast
    run.log = log
    monkeypatch.setattr(tr, "WORKSPACE", tmp_path)
    asyncio.run(run._sample(0, ["waterfall"], [{}], [{}]))
    assert (tmp_path / "run/samples/step000000_0.png").is_file()
    assert (tmp_path / "run/samples/step000000_0.mp4").is_file()
    sample_event = next(e for e in events if e["type"] == "sample_preview")
    assert sample_event["video_url"] == "/api/fs/preview?path=run%2Fsamples%2Fstep000000_0.mp4"
    assert run.session.samples[0]["video_url"] == sample_event["video_url"]


def test_sample_resolution_and_frames_helpers() -> None:
    from types import SimpleNamespace
    from latentflow.core.sampling import parse_sample_resolution, sample_frames_kwargs

    assert parse_sample_resolution({"sample_resolution": "512x512"}) == (512, 512)
    assert parse_sample_resolution({"sample_resolution": "832x480 (Video)"}) == (832, 480)
    assert parse_sample_resolution({"sample_resolution": "1280x720 (Video)"}) == (1280, 720)
    assert parse_sample_resolution({"sample_resolution": "custom", "custom_width": 640, "custom_height": 384}) == (640, 384)

    class VideoBackend:
        supports_video = True
        def sample(self, cond, neg, w, h, steps, cfg, seed, refs=None, frames=39):
            pass

    class ImageBackend:
        supports_video = False
        def sample(self, cond, neg, w, h, steps, cfg, seed):
            pass

    assert sample_frames_kwargs(VideoBackend(), {"sample_frames": 56}) == {"frames": 56}
    assert sample_frames_kwargs(VideoBackend(), {"sample_frames": 0}) == {}
    assert sample_frames_kwargs(ImageBackend(), {"sample_frames": 56}) == {}
    assert sample_frames_kwargs(SimpleNamespace(supports_video=True, sample=lambda a: a), {"sample_frames": 56}) == {}
