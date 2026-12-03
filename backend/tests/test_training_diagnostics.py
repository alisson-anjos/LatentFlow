from __future__ import annotations

import torch

from latentflow.training.diagnostics import BlockGradients


def test_block_gradients_follow_model_order() -> None:
    class Toy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(11))
            self.single_transformer_blocks = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(2))

        def forward(self, x):
            for block in [*self.transformer_blocks, *self.single_transformer_blocks]:
                x = block(x)
            return x

    model = Toy()
    tracker = BlockGradients(model)
    assert tracker.names[:3] == ["transformer_blocks.0", "transformer_blocks.1", "transformer_blocks.2"]
    assert tracker.names[-2:] == ["single_transformer_blocks.0", "single_transformer_blocks.1"]
    model(torch.ones(1, 2)).sum().backward()
    values = tracker.measure()
    assert len(values) == 13 and all(v > 0 for v in values)
