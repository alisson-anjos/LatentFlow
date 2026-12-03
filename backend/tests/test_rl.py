from __future__ import annotations

import torch

from latentflow.models.common.lora import inject_lora, lora_disabled
from latentflow.training.rl import grpo


def test_advantages_are_relative_to_the_group() -> None:
    values = grpo.advantages([2.0, 4.0, 6.0])
    assert values[0] < 0 < values[2] and abs(sum(values)) < 1e-9
    assert grpo.advantages([5.0, 5.0]) == [0.0, 0.0]


def test_policy_gradient_moves_towards_the_rewarded_sample() -> None:
    weight = torch.zeros(16, requires_grad=True)
    still = lambda x, level: torch.zeros_like(x)
    start = torch.randn(16)
    final, steps = grpo.rollout(still, start, (1.0, 0.5, 0.0), 0.5, torch.Generator().manual_seed(0))
    assert len(steps) == 1 and final.shape == (16,)
    policy, divergence = grpo.policy_loss(lambda x, s: weight.expand_as(x), still, steps[0], 1.0, 0.5)
    policy.backward()
    assert float(divergence) == 0.0
    # a gradient step must bring the transition mean closer to the drawn sample
    distance = lambda v: ((steps[0].following - grpo.transition_mean(steps[0].state, v, 1.0, 0.5, 0.5)) ** 2).sum()
    assert distance(-1e-2 * weight.grad) < distance(torch.zeros(16))


def test_without_fresh_noise_a_transition_is_the_euler_step() -> None:
    x, v = torch.randn(8), torch.randn(8)
    torch.testing.assert_close(grpo.transition_mean(x, v, 0.8, 0.3, 0.0), x + (0.3 - 0.8) * v)


def test_adapters_can_be_switched_off() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    inject_lora(model, ["0"], 2, 2.0)
    torch.nn.init.ones_(model[0].lora_up)
    x = torch.randn(3, 4)
    with lora_disabled(model):
        base = model(x)
    torch.testing.assert_close(base, model[0].base(x))
    assert not torch.allclose(model(x), base)
