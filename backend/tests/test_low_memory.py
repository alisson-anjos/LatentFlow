from __future__ import annotations

import torch
from torch import nn

from latentflow.training.memory.encoder import encoder_plan, place_encoder
from latentflow.training.memory.quantize import QUANTIZATIONS, quantize_linear


def test_every_quantization_stays_close_to_the_weight() -> None:
    torch.manual_seed(0)
    layer = nn.Linear(256, 32, bias=False)
    x = torch.randn(4, 256)
    for kind in QUANTIZATIONS:
        compressed = quantize_linear(layer, kind, torch.device("cpu"))
        error = (compressed(x) - layer(x)).norm() / layer(x).norm()
        assert error < 0.15, (kind, float(error))


class _Tower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(16, 16) for _ in range(3))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def test_an_encoder_sent_layer_by_layer_gives_the_same_answer() -> None:
    torch.manual_seed(0)
    model = _Tower()
    x = torch.randn(2, 16)
    wanted = model(x)
    plan = encoder_plan({"quantization": "bf16", "layer_offload": True})
    assert plan.active and plan.swapped_blocks == -1
    torch.testing.assert_close(place_encoder(model, model.layers, plan, torch.device("cpu"))(x), wanted)
    assert not encoder_plan({"quantization": "bf16"}).active
