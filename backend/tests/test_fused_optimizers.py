from __future__ import annotations

import torch
from torch import nn

from latentflow.engine.fused_optimizers import Automagic2
from latentflow.engine.optimizers import build_optimizer
from latentflow.training.diagnostics import BlockGradients


class Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.blocks = nn.ModuleList([nn.Linear(8, 8, bias=True)])

    def forward(self, x):
        return self.blocks[0](x)


def test_automagic2_trains_inside_backward_and_reports_gradients() -> None:
    model, x = Toy(), torch.randn(64, 8)
    target = x @ torch.randn(8, 8)
    optimizer, label = build_optimizer(model.parameters(), {"optimizer_type": "Automagic2", "learning_rate": 1e-3, "lr_bump": 1e-4, "max_lr": 2e-2})
    assert isinstance(optimizer, Automagic2) and "v2" in label
    blocks = BlockGradients(model)
    losses = []
    for _ in range(200):
        loss = (model(x) - target).pow(2).mean()
        loss.backward()
        assert all(p.grad is None for p in model.parameters())  # consumed by the hook
        losses.append(float(loss))
    assert losses[-1] < 0.6 * losses[0], (losses[0], losses[-1])
    assert optimizer.gradient_norm() > 0 and blocks.measure(optimizer)[0] > 0
    assert optimizer.mean_learning_rate() > 1e-3  # consistent gradients raise the rate


def test_accumulation_updates_only_on_the_last_backward() -> None:
    model, x = Toy(), torch.randn(16, 8)
    optimizer = Automagic2(model.parameters(), lr=1e-3)
    before = model.blocks[0].weight.detach().clone()
    optimizer.accumulating = True
    model(x).pow(2).mean().backward()
    assert torch.equal(model.blocks[0].weight, before) and model.blocks[0].weight.grad is not None
    optimizer.accumulating = False
    model(x).pow(2).mean().backward()
    assert not torch.equal(model.blocks[0].weight, before) and model.blocks[0].weight.grad is None


def test_automagic3_and_4_learn_and_survive_a_checkpoint() -> None:
    for name in ("Automagic3", "Automagic4"):
        model, x = Toy(), torch.randn(64, 8)
        torch.manual_seed(1)
        target = x @ torch.randn(8, 8)
        optimizer, _ = build_optimizer(model.parameters(), {"optimizer_type": name, "learning_rate": 1e-3, "max_lr": 5e-2})
        losses = []
        for _ in range(250):
            loss = (model(x) - target).pow(2).mean()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        assert losses[-1] < 0.6 * losses[0], (name, losses[0], losses[-1])
        assert optimizer.mean_learning_rate() != 1e-3
        saved = optimizer.state_dict()
        other, _ = build_optimizer(Toy().parameters(), {"optimizer_type": name, "learning_rate": 1e-3, "max_lr": 5e-2})
        other.load_state_dict(saved)
        state = next(iter(other.state.values()))
        assert state["sign_history"].dtype == torch.uint8 and state["lr"].dtype == torch.float32
