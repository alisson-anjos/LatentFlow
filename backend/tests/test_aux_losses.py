from __future__ import annotations

import pytest
import torch

from latentflow.core import GraphCompiler
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload
from latentflow.models.vision import dinov2, dinov3, siglip
from latentflow.models.vision.layers import selected_layers
from latentflow.models.vision.lpips import LpipsVGG
from latentflow.training.aux_losses import StepView, build_aux_stack
from latentflow.training.aux_losses.mixer import Mixer, MixerSettings
from latentflow.training.aux_losses.schedule import scheduled_weight


def test_weight_schedules() -> None:
    assert scheduled_weight("constant", 0.5, 1, 100) == 0.5
    assert scheduled_weight("constant", 0.5, 1, 100, start=50) == 0.5  # the field is hidden for this schedule
    assert scheduled_weight("step_gate", 0.5, 4, 100, start=4) == 0 and scheduled_weight("step_gate", 0.5, 5, 100, start=4) == 0.5
    assert scheduled_weight("linear_warmup", 1.0, 5, 100) == pytest.approx(0.5)
    assert scheduled_weight("cosine_decay", 1.0, 100, 100) == pytest.approx(0.0, abs=1e-9)
    assert scheduled_weight("constant", 1.0, 11, 100, end=10) == 0


def test_mixer_weights_ports_warmup_and_balancing() -> None:
    prediction = torch.tensor([2.0], requires_grad=True)
    main, aux = (prediction**2).sum(), (100 * prediction).sum()
    mixer = Mixer(MixerSettings(primary_weight=2.0, port_weights={"p": 0.5}, warmup=10), ["p"])
    total, weights = mixer(main, [("p", aux, 0.4)], step=5, prediction=prediction)
    assert weights == {"primary": 2.0, "p": pytest.approx(0.1)}
    assert float(total) == pytest.approx(2 * 4 + 0.1 * 200)
    balanced, weights = Mixer(MixerSettings(strategy="gradnorm_auto"), ["p"])(main, [("p", aux, 1.0)], 1, prediction)
    assert weights["p"] == pytest.approx(4 / 100)  # same gradient size as the main loss
    learned = Mixer(MixerSettings(strategy="uncertainty_homoscedastic"), ["p"])
    learned(main, [("p", aux, 1.0)], 1, prediction)[0].backward()
    assert learned.log_variance.grad is not None


def _graph(connect_mixer: bool = True) -> object:
    nodes = [GraphNode(id="fft", type="perceptual_loss", params={"backbone": "FFT High-Frequency", "weight_schedule": "constant",
                                                                    "loss_weight": 1.0, "max_timestep": 0.5}),
             GraphNode(id="mix", type="loss_mixer", params={"weight_2": 0.5, "aux_warmup_steps": 0}),
             GraphNode(id="tr", type="trainer_engine")]
    edges = [GraphEdge(id="a", source="fft", source_handle="loss", target="mix", target_handle="loss_2")]
    if connect_mixer:
        edges.append(GraphEdge(id="b", source="mix", source_handle="loss", target="tr", target_handle="loss"))
    return GraphCompiler.compile(GraphPayload(name="l", nodes=nodes, edges=edges))


def test_wired_losses_train_through_the_decoded_picture() -> None:
    stack = build_aux_stack(_graph())
    stack.load(torch.device("cpu"), torch.float32)
    clean = torch.rand(1, 3, 16, 16)
    guess = (clean + 0.2 * torch.randn_like(clean)).requires_grad_()
    main = guess.sum() * 0
    total = stack(main, StepView(1, 10, 0.3, guess, clean, lambda z: z * 2 - 1), guess)
    total.backward()
    assert float(total) > 0 and guess.grad.abs().sum() > 0
    breakdown = stack.drain()
    assert breakdown["fft"]["weight"] == 0.5 and breakdown["fft"]["weighted"] == pytest.approx(float(total), rel=1e-5)
    # above the noise limit the term is skipped
    assert float(stack(main, StepView(2, 10, 0.9, guess, clean, lambda z: z), guess)) == 0
    assert stack.drain()["fft"]["raw"] == 0


def test_a_mixer_that_does_not_reach_the_trainer_is_not_used() -> None:
    assert build_aux_stack(_graph(connect_mixer=False)) is None


def test_backbones_run_and_return_the_requested_layers() -> None:
    pixels = torch.rand(1, 3, 64, 96)
    small3 = dinov3.DinoV3(dinov3.DinoV3Config(hidden=32, mlp=64, heads=2, depth=4))
    out = small3(pixels, selected_layers(4))
    assert len(out) == 4 and out[-1][0].shape == (1, 1, 32) and out[-1][1].shape == (1, 4 * 6, 32)
    small2 = dinov2.DinoV2(dinov2.DinoV2Config(hidden=32, heads=2, depth=2, positions=17))
    assert small2(torch.rand(1, 3, 56, 84), [1])[0][1].shape == (1, 4 * 6, 32)
    sig = siglip.SigLipVision(siglip.SigLipConfig(hidden=32, mlp=64, heads=2, depth=2, image=56))
    assert sig(torch.rand(1, 3, 56, 56), [1])[0][1].shape == (1, 16, 32)
    lpips = LpipsVGG()
    for weight in lpips.weights:
        torch.nn.init.ones_(weight)
    a, b = torch.rand(1, 3, 32, 32) * 2 - 1, torch.rand(1, 3, 32, 32) * 2 - 1
    assert float(lpips(a, a)) == 0 and float(lpips(a, b)) > 0
