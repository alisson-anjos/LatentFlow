"""Unit and integration tests for LatentFlow's training control-flow nodes."""

from __future__ import annotations

import asyncio
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import latentflow.nodes  # noqa: F401
from latentflow.core.compiler import GraphCompiler
from latentflow.core.registry import NodeRegistry
from latentflow.core.types import CompiledPlan, GraphEdge, GraphNode, GraphPayload
from latentflow.engine.data_pipeline import Item
from latentflow.execution import ExecutionContext, execute_graph
from latentflow.training.aux_losses.base import AuxLoss, StepView
from latentflow.training.aux_losses.stack import build_aux_stack
from latentflow.training.conditions import ConditionTracker, TrainingState, eval_condition
from latentflow.training.config import SUPPORTED_NODES, unsupported_nodes, unwired_nodes
from latentflow.training.control_flow import (
    DatasetRouter,
    GatedAuxLoss,
    LossGateController,
    NoiseScheduleRouter,
    PrimaryLossGate,
    TrainingGuard,
)
from latentflow.training.encode_cache import canonical
from latentflow.training.stages import resolve_stage_node
from latentflow.training.telemetry import SampleInfo, node_cards


def _plan(nodes: list[GraphNode], edges: list[GraphEdge]) -> CompiledPlan:
    return CompiledPlan(
        workflow_name="test",
        modality="image",
        nodes_by_id={n.id: n for n in nodes},
        edges=edges,
        execution_order=[n.id for n in nodes],
        summary={},
    )


def test_item_stream_tag_does_not_change_encode_cache_key(tmp_path: Path) -> None:
    img = tmp_path / "sample.png"
    img.write_bytes(b"fake-png-bytes")
    plain = Item(path=img, caption="cat")
    tagged = Item(path=img, caption="cat", stream_tag="sw1:A")
    assert canonical(plain) == canonical(tagged)
    assert "stream_tag" not in canonical(tagged)[1]


def test_condition_engine_and_latch_ramp() -> None:
    assert eval_condition({"condition": "step_gte", "switch_step": 10}, TrainingState(step=9, max_steps=100)) is False
    assert eval_condition({"condition": "step_gte", "switch_step": 10}, TrainingState(step=10, max_steps=100)) is True
    assert eval_condition({"condition": "progress_gte", "switch_progress": 0.5}, TrainingState(step=51, max_steps=101)) is True
    assert eval_condition({"condition": "ema_loss_lte", "loss_threshold": 0.12}, TrainingState(step=5, max_steps=100, ema_loss=None)) is False
    assert eval_condition({"condition": "ema_loss_lte", "loss_threshold": 0.12}, TrainingState(step=5, max_steps=100, ema_loss=0.11)) is True
    assert eval_condition({"condition": "every_n_steps", "every_n": 3}, TrainingState(step=6, max_steps=100)) is True
    assert eval_condition({"condition": "step_range", "switch_step": 10, "end_step": 20}, TrainingState(step=15, max_steps=100)) is True
    assert eval_condition({"condition": "step_range", "switch_step": 10, "end_step": 20}, TrainingState(step=25, max_steps=100)) is False

    tracker = ConditionTracker({"condition": "ema_loss_lte", "loss_threshold": 0.10, "latch_switch": True, "transition_steps": 4})
    assert tracker.blend(TrainingState(step=1, max_steps=100, ema_loss=0.20)) == 0.0
    assert tracker.blend(TrainingState(step=5, max_steps=100, ema_loss=0.09)) == pytest.approx(0.25)
    # Even if EMA rises back above 0.10, latch keeps it ramping to 1.0
    assert tracker.blend(TrainingState(step=6, max_steps=100, ema_loss=0.15)) == pytest.approx(0.50)
    assert tracker.blend(TrainingState(step=8, max_steps=100, ema_loss=0.15)) == pytest.approx(1.0)


def test_dataset_router_modes_and_exclusions(tmp_path: Path) -> None:
    sw = GraphNode(id="sw1", type="dataset_switch", params={
        "mode": "switch_at_condition", "condition": "step_gte", "switch_step": 5,
    })
    trainer = GraphNode(id="tr1", type="trainer_engine", params={})
    plan = _plan([sw, trainer], [GraphEdge(id="e1", source="sw1", source_handle="media", target="tr1", target_handle="dataset")])
    items = [
        Item(path=tmp_path / "a1.png", stream_tag="sw1:A"),
        Item(path=tmp_path / "a2.png", stream_tag="sw1:A"),
        Item(path=tmp_path / "b1.png", stream_tag="sw1:B"),
        Item(path=tmp_path / "b2.png", stream_tag="sw1:B"),
    ]
    router = DatasetRouter.from_plan(plan, items)
    assert router is not None

    batch_early, notice_early = router.draw_batch(2, TrainingState(step=4, max_steps=10))
    assert set(batch_early).issubset({0, 1})
    assert notice_early is None

    batch_late, notice_late = router.draw_batch(2, TrainingState(step=5, max_steps=10))
    assert set(batch_late).issubset({2, 3})
    assert notice_late is not None and "A -> B" in notice_late

    # Live exclusions shrink pools cleanly
    infos = [SimpleNamespace(path=str(it.path)) for it in items]
    router.sync_exclusions(infos, {str(tmp_path / "b1.png")})
    assert router.pool_b == [3]

    # Alternate mode
    alt = DatasetRouter(
        GraphNode(id="sw2", type="dataset_switch", params={"mode": "alternate_steps", "steps_a": 2, "steps_b": 1}),
        [0, 1], [2, 3], rng=random.Random(0),
    )
    assert [alt.ratio_b(TrainingState(step=s, max_steps=10)) for s in (1, 2, 3, 4, 5, 6)] == [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]

    # Crossfade mode
    xfade = DatasetRouter(
        GraphNode(id="sw3", type="dataset_switch", params={
            "mode": "crossfade_a_to_b", "condition": "step_gte", "switch_step": 10, "transition_steps": 4,
        }),
        [0], [1], rng=random.Random(0),
    )
    assert xfade.ratio_b(TrainingState(step=9, max_steps=20)) == 0.0
    assert xfade.ratio_b(TrainingState(step=10, max_steps=20)) == pytest.approx(0.25)
    assert xfade.ratio_b(TrainingState(step=13, max_steps=20)) == pytest.approx(1.0)


def test_noise_schedule_router_switches_schedules() -> None:
    na = GraphNode(id="na", type="noise_scheduler", params={"distribution": "high_noise"})
    nb = GraphNode(id="nb", type="noise_scheduler", params={"distribution": "clean_end_likeness"})
    sw = GraphNode(id="nsw", type="noise_schedule_switch", params={
        "condition": "progress_gte", "switch_progress": 0.5, "transition_steps": 0,
    })
    tr = GraphNode(id="tr", type="trainer_engine", params={})
    plan = _plan(
        [na, nb, sw, tr],
        [
            GraphEdge(id="e1", source="na", source_handle="schedule", target="nsw", target_handle="schedule_a"),
            GraphEdge(id="e2", source="nb", source_handle="schedule", target="nsw", target_handle="schedule_b"),
            GraphEdge(id="e3", source="nsw", source_handle="schedule", target="tr", target_handle="noise_schedule"),
        ],
    )
    router = NoiseScheduleRouter.from_plan(plan)
    assert router is not None
    sched1, notice1 = router.resolve(TrainingState(step=1, max_steps=11))
    assert sched1["distribution"] == "high_noise"
    assert notice1 is None
    sched2, notice2 = router.resolve(TrainingState(step=6, max_steps=11))
    assert sched2["distribution"] == "clean_end_likeness"
    assert notice2 is not None and "Schedule A -> Schedule B" in notice2


class _CountingAuxLoss(AuxLoss):
    label = "Counting"
    color = "#f87171"

    def __init__(self, node: GraphNode) -> None:
        super().__init__(node)
        self.calls = 0

    def compare(self, view: StepView) -> torch.Tensor:
        self.calls += 1
        return (view.predicted - view.clean).pow(2).mean()


def test_gated_aux_loss_skips_compute_when_closed_and_ramps_when_open() -> None:
    gate_node = GraphNode(id="g1", type="loss_gate", params={
        "condition": "ema_loss_lte", "loss_threshold": 0.15, "ramp_steps": 2, "weight_true": 1.0, "weight_false": 0.0, "latch": True,
    })
    inner = _CountingAuxLoss(GraphNode(id="aux1", type="perceptual_loss", params={"loss_weight": 0.4, "max_timestep": 1.0}))
    state_box = [TrainingState(step=1, max_steps=100, ema_loss=0.30)]
    gated = GatedAuxLoss(inner, LossGateController(gate_node), "loss_true", state_box)

    t = torch.zeros(1, 4, 4, 4)
    view1 = StepView(1, 100, 0.5, t, t, lambda x: x)
    assert gated.applies(view1) is False
    assert inner.calls == 0

    # Gate opens at step 10 -> ramp_steps=2 -> 0.5x on step 10, 1.0x on step 11
    state_box[0] = TrainingState(step=10, max_steps=100, ema_loss=0.10)
    view10 = StepView(10, 100, 0.5, t, t, lambda x: x)
    assert gated.applies(view10) is True
    assert gated.weight(10, 100) == pytest.approx(0.2)  # 0.4 * 0.5
    gated.compare(view10)
    assert inner.calls == 1

    state_box[0] = TrainingState(step=11, max_steps=100, ema_loss=0.10)
    assert gated.weight(11, 100) == pytest.approx(0.4)


def test_primary_loss_gate_and_aux_stack_wiring() -> None:
    l1 = GraphNode(id="l1", type="custom_loss", params={"formula": "mse(pred, target)"})
    l2 = GraphNode(id="l2", type="custom_loss", params={"formula": "l1(pred, target)"})
    gate = GraphNode(id="g1", type="loss_gate", params={
        "condition": "step_gte", "switch_step": 10, "ramp_steps": 0, "weight_true": 1.0, "weight_false": 1.0,
    })
    tr = GraphNode(id="tr", type="trainer_engine", params={})
    plan = _plan(
        [l1, l2, gate, tr],
        [
            GraphEdge(id="e1", source="l2", source_handle="loss", target="g1", target_handle="loss_true"),
            GraphEdge(id="e2", source="l1", source_handle="loss", target="g1", target_handle="loss_false"),
            GraphEdge(id="e3", source="g1", source_handle="loss", target="tr", target_handle="loss"),
        ],
    )
    primary = PrimaryLossGate.from_plan(plan)
    assert primary is not None
    pred = torch.tensor([2.0])
    target = torch.tensor([0.0])
    # Step 5 (false branch -> mse = 4.0); Step 10 (true branch -> l1 = 2.0)
    assert float(primary(TrainingState(step=5, max_steps=20), pred=pred, target=target)) == pytest.approx(4.0)
    assert float(primary(TrainingState(step=10, max_steps=20), pred=pred, target=target)) == pytest.approx(2.0)

    # Aux stack wiring through loss_gate
    p_loss = GraphNode(id="p1", type="perceptual_loss", params={"backbone": "FFT", "loss_weight": 0.2})
    aux_plan = _plan(
        [p_loss, gate, tr],
        [
            GraphEdge(id="a1", source="p1", source_handle="loss", target="g1", target_handle="loss_true"),
            GraphEdge(id="a2", source="g1", source_handle="loss", target="tr", target_handle="loss"),
        ],
    )
    stack = build_aux_stack(aux_plan, state_box=[TrainingState(step=1, max_steps=20)])
    assert stack is not None
    assert len(stack.losses) == 1
    assert isinstance(stack.losses[0], GatedAuxLoss)
    assert "g1" in stack.gate_controllers


def test_training_guard_spike_best_lr_and_early_stop() -> None:
    guard = TrainingGuard(GraphNode(id="tg1", type="training_guard", params={
        "ema_alpha": 0.5,
        "min_steps": 2,
        "save_best_checkpoint": True,
        "best_cooldown_steps": 2,
        "early_stop_on_plateau": True,
        "patience_steps": 3,
        "min_delta": 0.01,
        "reduce_lr_on_plateau": True,
        "lr_patience": 2,
        "lr_decay_factor": 0.5,
        "skip_grad_spike": True,
        "max_grad_spike": 8.0,
    }))
    assert guard.should_skip_step(12.5) is True
    assert guard.should_skip_step(2.0) is False
    assert guard.skipped_steps == 1

    # Step 1: below min_steps -> sets initial best, does not save yet
    a1 = guard.observe(1, 0.50, 1.0)
    assert not a1.save_best and not a1.early_stop
    # Step 2: improves at min_steps -> saves best
    a2 = guard.observe(2, 0.20, 1.0)
    assert a2.save_best is True
    # Steps 3, 4, 5: plateau -> LR decays at step 4 (patience 2), early stop at step 5 (patience 3)
    a3 = guard.observe(3, 0.35, 1.0)
    assert not a3.lr_scale_changed and not a3.early_stop
    a4 = guard.observe(4, 0.35, 1.0)
    assert a4.lr_scale_changed is True and a4.lr_scale == pytest.approx(0.5)
    a5 = guard.observe(5, 0.35, 1.0)
    assert a5.early_stop is True


def test_control_flow_nodes_registered_supported_and_executable(tmp_path: Path) -> None:
    for node_type in ("dataset_switch", "noise_schedule_switch", "loss_gate", "training_guard"):
        assert NodeRegistry.get(node_type) is not None
        assert node_type in SUPPORTED_NODES

    # Verify standalone execution via execute_graph
    payload = GraphPayload(
        nodes=[
            GraphNode(id="ns1", type="noise_scheduler", params={"distribution": "high_noise"}),
            GraphNode(id="ns2", type="noise_scheduler", params={"distribution": "low_noise"}),
            GraphNode(id="nsw", type="noise_schedule_switch", params={"condition": "step_gte", "switch_step": 100}),
            GraphNode(id="lg", type="loss_gate", params={"condition": "ema_loss_lte", "loss_threshold": 0.1}),
            GraphNode(id="tg", type="training_guard", params={"save_best_checkpoint": True, "early_stop_on_plateau": True}),
        ],
        edges=[
            GraphEdge(id="e1", source="ns1", source_handle="schedule", target="nsw", target_handle="schedule_a"),
            GraphEdge(id="e2", source="ns2", source_handle="schedule", target="nsw", target_handle="schedule_b"),
        ],
    )
    plan = GraphCompiler().compile(payload)
    assert not unsupported_nodes(list(plan.nodes_by_id.values()))
    assert resolve_stage_node(plan, "timestep") == "nsw"
    assert resolve_stage_node(plan, "loss") == "lg"
    assert resolve_stage_node(plan, "guard") == "tg"
    assert "loss_gate" in unwired_nodes(plan)
    assert "training_guard" in unwired_nodes(plan)

    async def _noop_log(*_args, **_kwargs) -> None:
        return None

    ctx = ExecutionContext(plan=plan, workspace=tmp_path, log=_noop_log)
    results = asyncio.run(execute_graph(ctx))
    assert results["nsw"].label == "Noise Switch"
    assert results["lg"].label == "Loss Gate"
    assert results["tg"].label == "Training Guard"

    # Also test dataset_switch end-to-end with two real image inputs
    from PIL import Image

    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(img_a)
    Image.new("RGB", (64, 64), (0, 0, 255)).save(img_b)
    ds_payload = GraphPayload(
        nodes=[
            GraphNode(id="la", type="load_image", params={"image_path": str(img_a), "caption": "red"}),
            GraphNode(id="lb", type="load_image", params={"image_path": str(img_b), "caption": "blue"}),
            GraphNode(id="sw", type="dataset_switch", params={"mode": "switch_at_condition", "condition": "step_gte", "switch_step": 10}),
        ],
        edges=[
            GraphEdge(id="d1", source="la", source_handle="media", target="sw", target_handle="media"),
            GraphEdge(id="d2", source="lb", source_handle="media", target="sw", target_handle="b"),
        ],
    )
    ds_plan = GraphCompiler().compile(ds_payload)
    ds_res = asyncio.run(execute_graph(ExecutionContext(plan=ds_plan, workspace=tmp_path, log=_noop_log)))
    routed = ds_res["sw"].values["media"]
    assert len(routed) == 2
    assert {item.stream_tag for item in routed} == {"sw:A", "sw:B"}

    # Verify node_cards displays control_cards
    sample = SampleInfo(name="x.png", path=str(tmp_path / "x.png"), caption="test", thumbnail="", latent_shape="[1,4,8,8]", text_shape="[1,8,64]")
    cards = node_cards(
        plan, sample, images=1, loss=0.1, grad_norm=0.5, lr=1e-4, vram_mb=0, step_ms=10.0, load_ms=0.0, stage_ms={},
        control_cards={"tg": {"primary_label": "EMA / Best", "primary_value": "0.10 / 0.09", "chart_key": "ema_loss", "chart_value": 0.1}},
    )
    assert cards["tg"]["primary_value"] == "0.10 / 0.09"


def test_bugfix_regressions_compiler_latch_falsy_noise_offset_resume_and_alerts(tmp_path: Path) -> None:
    from latentflow.training.config import read_config
    from latentflow.training.control_flow import apply_noise_offset
    from latentflow.training.resume import find_resume_point, load_control_flow_state

    # Bug 2: compiler strips unconnected nodes from execution_order too (when trainer_engine is present)
    payload = GraphPayload(
        nodes=[
            GraphNode(id="ns1", type="noise_scheduler", params={"distribution": "high_noise"}),
            GraphNode(id="ns2", type="noise_scheduler", params={"distribution": "low_noise"}),
            GraphNode(id="nsw", type="noise_schedule_switch", params={"condition": "step_gte", "switch_step": 10}),
            GraphNode(id="tr", type="trainer_engine", params={}),
            GraphNode(id="stray", type="data_preview", params={}),
        ],
        edges=[
            GraphEdge(id="e1", source="ns1", source_handle="schedule", target="nsw", target_handle="schedule_a"),
            GraphEdge(id="e2", source="ns2", source_handle="schedule", target="nsw", target_handle="schedule_b"),
            GraphEdge(id="e3", source="nsw", source_handle="schedule", target="tr", target_handle="noise_schedule"),
        ],
    )
    plan = GraphCompiler().compile(payload)
    assert "stray" not in plan.nodes_by_id
    assert "stray" not in plan.execution_order

    # Bug 3: step_range and every_n_steps must NOT latch forever even when latch=True
    range_tracker = ConditionTracker({"condition": "step_range", "switch_step": 5, "end_step": 7, "latch": True}, latch_key="latch")
    assert range_tracker.active(TrainingState(step=4, max_steps=20)) is False
    assert range_tracker.active(TrainingState(step=5, max_steps=20)) is True
    assert range_tracker.active(TrainingState(step=8, max_steps=20)) is False

    every_tracker = ConditionTracker({"condition": "every_n_steps", "every_n": 3, "latch": True}, latch_key="latch")
    assert every_tracker.active(TrainingState(step=3, max_steps=20)) is True
    assert every_tracker.active(TrainingState(step=4, max_steps=20)) is False

    # Bug 10: explicit 0.0 threshold must not coerce to default 0.5 / 0.10
    assert eval_condition({"condition": "progress_gte", "switch_progress": 0.0}, TrainingState(step=1, max_steps=10)) is True
    assert eval_condition({"condition": "ema_loss_lte", "loss_threshold": 0.0}, TrainingState(step=1, max_steps=10, ema_loss=0.05)) is False

    # Bug 6: noise_offset works for 3D audio, 4D image, and 5D video latents; snr_gamma falls back to noise_scheduler
    for shape in ((1, 16, 32), (1, 16, 8, 8), (1, 16, 5, 8, 8)):
        z = torch.zeros(shape)
        assert apply_noise_offset(z, 0.0).equal(z)
        shifted = apply_noise_offset(z, 0.1)
        assert shifted.shape == z.shape

    snr_plan = _plan(
        [
            GraphNode(id="ns", type="noise_scheduler", params={"snr_gamma": 5.0}),
            GraphNode(id="cl", type="custom_loss", params={"snr_gamma": 0.0}),
            GraphNode(id="d1", type="dataset_loader", params={"trigger_word": "tok_a"}),
            GraphNode(id="d2", type="dataset_loader", params={"trigger_word": "tok_b"}),
            GraphNode(id="tr", type="trainer_engine", params={}),
        ],
        [
            GraphEdge(id="e1", source="ns", source_handle="schedule", target="tr", target_handle="noise_schedule"),
            GraphEdge(id="e2", source="cl", source_handle="loss", target="tr", target_handle="loss"),
        ],
    )
    cfg = read_config(snr_plan, 100, 1e-4, "mse(pred, target)", tmp_path, "run1")
    assert cfg.snr_gamma == pytest.approx(5.0)
    # Bug 9: multiple dataset_loaders do not bleed global trigger_word
    assert cfg.trigger_word == ""

    # Bug 8 & 11: find_resume_point ignores *_best.safetensors & control_flow_state round-trips
    from safetensors.torch import save_file

    save_file({"a": torch.zeros(1)}, str(tmp_path / "lora_step000010.safetensors"), metadata={"ss_steps": "10"})
    save_file({"a": torch.zeros(1)}, str(tmp_path / "lora_best.safetensors"), metadata={"ss_steps": "10"})
    rp = find_resume_point(tmp_path)
    assert rp.weights.name == "lora_step000010.safetensors"

    state_file = tmp_path / "latest_optimizer_state.pt"
    torch.save({"step": 10, "optimizer_state_dict": {}, "control_flow_state": {"ema_loss": 0.07, "guard": {"lr_scale": 0.5}}}, state_file)
    restored = load_control_flow_state(state_file)
    assert restored["ema_loss"] == pytest.approx(0.07)
    assert restored["guard"]["lr_scale"] == pytest.approx(0.5)


def test_control_flow_compatible_with_every_registered_model_family() -> None:
    """Verify control-flow nodes compile cleanly with every native model family in FAMILIES."""
    from latentflow.training.backends import FAMILIES

    assert len(FAMILIES) >= 6
    for arch_name in FAMILIES:
        payload = GraphPayload(
            nodes=[
                GraphNode(id="da", type="dataset_loader", params={"source_uri": "./workspace/datasets/a"}),
                GraphNode(id="db", type="dataset_loader", params={"source_uri": "./workspace/datasets/b"}),
                GraphNode(id="sw", type="dataset_switch", params={"mode": "switch_at_condition", "condition": "step_gte", "switch_step": 50}),
                GraphNode(id="dit", type="dit_model", params={"architecture": arch_name}),
                GraphNode(id="lora", type="lora_adapter", params={"rank": 16}),
                GraphNode(id="na", type="noise_scheduler", params={"distribution": "high_noise"}),
                GraphNode(id="nb", type="noise_scheduler", params={"distribution": "clean_end_likeness"}),
                GraphNode(id="nsw", type="noise_schedule_switch", params={"condition": "progress_gte", "switch_progress": 0.5}),
                GraphNode(id="l1", type="custom_loss", params={"formula": "mse(pred, target)"}),
                GraphNode(id="l2", type="custom_loss", params={"formula": "l1(pred, target)"}),
                GraphNode(id="lg", type="loss_gate", params={"condition": "step_gte", "switch_step": 50, "weight_false": 1.0}),
                GraphNode(id="opt", type="optimizer", params={"optimizer_type": "AdamW"}),
                GraphNode(id="tr", type="trainer_engine", params={"max_steps": 100}),
                GraphNode(id="tg", type="training_guard", params={"save_best_checkpoint": True, "skip_grad_spike": True}),
            ],
            edges=[
                GraphEdge(id="e1", source="da", source_handle="media", target="sw", target_handle="media"),
                GraphEdge(id="e2", source="db", source_handle="media", target="sw", target_handle="b"),
                GraphEdge(id="e3", source="sw", source_handle="text", target="dit", target_handle="text"),
                GraphEdge(id="e4", source="lora", source_handle="lora", target="dit", target_handle="lora"),
                GraphEdge(id="e5", source="dit", source_handle="model", target="opt", target_handle="model"),
                GraphEdge(id="e6", source="opt", source_handle="optimizer", target="tr", target_handle="optimizer"),
                GraphEdge(id="e7", source="na", source_handle="schedule", target="nsw", target_handle="schedule_a"),
                GraphEdge(id="e8", source="nb", source_handle="schedule", target="nsw", target_handle="schedule_b"),
                GraphEdge(id="e9", source="nsw", source_handle="schedule", target="tr", target_handle="noise_schedule"),
                GraphEdge(id="e10", source="dit", source_handle="prediction", target="l1", target_handle="prediction"),
                GraphEdge(id="e11", source="dit", source_handle="prediction", target="l2", target_handle="prediction"),
                GraphEdge(id="e12", source="l2", source_handle="loss", target="lg", target_handle="loss_true"),
                GraphEdge(id="e13", source="l1", source_handle="loss", target="lg", target_handle="loss_false"),
                GraphEdge(id="e14", source="lg", source_handle="loss", target="tr", target_handle="loss"),
                GraphEdge(id="e15", source="tr", source_handle="metrics", target="tg", target_handle="metrics"),
            ],
        )
        plan = GraphCompiler().compile(payload)
        assert not unsupported_nodes(list(plan.nodes_by_id.values())), f"{arch_name} had unsupported nodes"
        assert NoiseScheduleRouter.from_plan(plan) is not None, f"{arch_name} missing NoiseScheduleRouter"
        assert PrimaryLossGate.from_plan(plan) is not None, f"{arch_name} missing PrimaryLossGate"
        assert TrainingGuard.from_plan(plan) is not None, f"{arch_name} missing TrainingGuard"


def test_mcp_and_assistant_expose_updated_tools_and_guides() -> None:
    from latentflow.assistant.tools.guides import GUIDES
    from latentflow.assistant.tools.runs import RUN_TOOLS
    from latentflow.mcp_routes import ROUTE_TOOLS

    mcp_names = {t.name for t in ROUTE_TOOLS}
    for expected in (
        "latentflow_free_vram",
        "latentflow_stop_all_training",
        "latentflow_list_model_locations",
        "latentflow_inspect_architect_file",
        "latentflow_get_run_atlas",
    ):
        assert expected in mcp_names

    run_tool_names = {t.name for t in RUN_TOOLS}
    for expected in ("start_run", "free_vram", "save_checkpoint_now", "cancel_queued", "set_sample_exclusion"):
        assert expected in run_tool_names
    start_tool = next(t for t in RUN_TOOLS if t.name == "start_run")
    assert "target_node_id" in start_tool.properties

    for guide in ("MODEL_ARCHITECT", "MODEL_ATLAS", "MULTI_GPU", "GROUNDED_SEGMENTATION", "NODES"):
        assert guide in GUIDES
