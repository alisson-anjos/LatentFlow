from types import SimpleNamespace

import pytest
import torch
from torch import nn

from latentflow.training.atlas_trace import ForwardTrace


def test_trace_records_branching_and_ignores_intermediate_operations():
    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Linear(2, 2)
            self.left = nn.ReLU()
            self.right = nn.Sigmoid()
            self.merge = nn.Identity()

        def forward(self, x):
            y = self.project(x)
            return self.merge(self.left(input=y) + self.right(y))

    model = Branch()
    trace = ForwardTrace(3)
    x = torch.ones(1, 2)
    result = trace.predict(SimpleNamespace(transformer=model, predict=model), x)
    torch.testing.assert_close(result, model(x))
    assert trace.snapshot()["edges"] == [(1, 2, 1, (1, 2), "float32"), (1, 3, 1, (1, 2), "float32")]
    assert trace.snapshot()["step"] == 3
    assert not trace._sources
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_failed_prediction_is_not_retried_and_hooks_are_removed():
    model = nn.Sequential(nn.Identity(), nn.Linear(3, 1))
    trace = ForwardTrace(4)
    with pytest.raises(RuntimeError):
        trace.predict(SimpleNamespace(transformer=model, predict=model), torch.ones(1, 2))
    assert trace.calls[1] == 1
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_trace_skips_inplace_mutation_and_unknown_layout():
    class Mutate(nn.Sequential):
        def forward(self, x):
            y = self[0](x)
            y.add_(1)
            return self[1](y)

    model = Mutate(nn.Linear(2, 2), nn.Sigmoid())
    backend = SimpleNamespace(transformer=model, predict=model)
    trace = ForwardTrace(5)
    trace.predict(backend, torch.ones(1, 2))
    assert not trace.edges
    changed = ForwardTrace(6, [{"path": "different"}])
    changed.predict(backend, torch.ones(1, 2))
    assert changed.failed
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_trace_records_operations_separately_and_preserves_output():
    class Branched(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b, self.merge = nn.ReLU(), nn.Sigmoid(), nn.Identity()

        def forward(self, x):
            return self.merge(self.a(x).reshape(2, 1) + self.b(x).reshape(2, 1))

    model = Branched()
    x = torch.tensor([[-2., 4.]])
    trace = ForwardTrace(8)
    y = trace.predict(SimpleNamespace(transformer=model, predict=model), x)
    torch.testing.assert_close(y, model(x))
    snapshot = trace.snapshot()
    assert not trace.failed and not snapshot["partial"]
    assert snapshot["edges"] == []
    assert {(a, b) for a, b, *_ in snapshot["via"]} == {(1, 3), (2, 3)}
    assert all(path[-1] == "aten::add" for *_, path in snapshot["via"])
    assert snapshot["io"][3]["input"] == ((2, 1), "float32")


def test_qwen_norm_attention_and_residual_lineage_on_cpu():
    from latentflow.models.qwen_image21.transformer import QwenImage21Config, QwenImage21Transformer
    from latentflow.training.model_atlas import inspect_model

    config = QwenImage21Config(channels=4, layers=2, heads=2, head_dim=8, context_dim=6, axes=(2, 2, 4))
    model = QwenImage21Transformer(config)
    for param in model.parameters():
        torch.nn.init.normal_(param, std=.1)
    args = (torch.randn(1, 4, 4, 4), torch.tensor([.5]), torch.randn(1, 5, 6), torch.zeros(5, dtype=torch.bool))
    rows = inspect_model(model, [])
    trace = ForwardTrace(1, rows)
    actual = trace.predict(SimpleNamespace(transformer=model, predict=model), *args)
    torch.testing.assert_close(actual, model(*args))
    edges = {(rows[a]["path"], rows[b]["path"]): ops for a, b, *_, ops in trace.snapshot()["via"]}
    stem = "transformer_blocks.0."
    assert "aten::mul" in edges[stem+"img_norm1", stem+"attn.to_q"]
    assert "aten::add" in edges[stem+"attn", stem+"img_norm2"]
    assert "aten::view" in edges[stem+"attn.to_q", stem+"attn.norm_q"]


def test_budget_keeps_prediction_and_flags_incomplete_sample():
    model = nn.Sequential(nn.Linear(2, 2), nn.Sigmoid())
    trace = ForwardTrace(3)
    trace.remaining = 2
    x = torch.ones(1, 2)
    result = trace.predict(SimpleNamespace(transformer=model, predict=model), x)
    torch.testing.assert_close(result, model(x))
    assert trace.snapshot()["limited"] and trace.partial and not trace.failed
    assert trace.remaining == 0
    assert not trace._sources and trace.ops is None


def test_cost_uses_only_recent_unsampled_steps(monkeypatch):
    from latentflow.training import atlas_cost

    monkeypatch.setattr(atlas_cost, "_memory", lambda device: (123.5, None))
    cost = atlas_cost.AtlasCost()
    device = torch.device("cpu")
    assert cost.observe(device, 99, True) == {"ms": 99, "rss_mib": 123.5}
    for ms in range(10):
        cost.observe(device, ms, False)
    sample = cost.observe(device, 10, True)
    assert sample["delta_ms"] == 4.5 and sample["delta_rss_mib"] == 0
    assert "cuda_mib" not in sample
