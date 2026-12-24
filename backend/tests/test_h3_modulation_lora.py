import pytest
import torch

from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.lora import inject_lora, matching_linears
from tests.test_h3_merged_middle import _model, _run

EVERY_LAYER = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2", "adaln_proj.linear"]
ESCAPED = [name.replace(".", r"\.") for name in EVERY_LAYER]


def test_the_modulation_and_the_refiner_can_be_selected() -> None:
    names = matching_linears(_model(), ESCAPED)
    assert "blocks.0.adaln_proj.linear" in names and any(n.startswith("token_refiner.") for n in names)


def test_a_lora_on_the_modulation_trains_and_changes_the_output() -> None:
    model = _model().eval()
    before = _run(model)
    trainable = inject_lora(model, [r"blocks\.\d+\.adaln_proj\.linear"], 2, 2, AdapterSpec.of(False))
    first = lambda out: out[0] if isinstance(out, tuple) else out  # noqa: E731
    assert torch.allclose(first(_run(model)), first(before), atol=1e-5)  # a new LoRA changes nothing
    first(_run(model)).square().sum().backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in trainable)
    with torch.no_grad():
        for p in trainable:
            p.add_(1.0)
    assert not torch.allclose(first(_run(model)), first(before), atol=1e-3)
