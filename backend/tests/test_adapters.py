import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from latentflow.models.common.adapters import KINDS, AdapterSpec
from latentflow.models.common.lora import inject_lora, load_lora, lora_disabled, save_lora

SPECS = [AdapterSpec(kind) for kind in KINDS] + [AdapterSpec("LoHa", True), AdapterSpec("LoKr", True),
                                                 AdapterSpec("LoKr", factor=4, decompose_both=True)]


def _model():
    torch.manual_seed(3)
    return nn.Sequential()


def _build(spec, rank=2):
    torch.manual_seed(3)
    model = nn.Module()
    model.proj = nn.Linear(48, 64)
    base = model.proj.weight.detach().clone()
    parameters = inject_lora(model, ["proj"], rank, rank / 2, spec)
    return model, base, parameters


@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_an_adapter_starts_at_the_base_model_trains_saves_and_loads(spec, tmp_path) -> None:
    model, base, parameters = _build(spec)
    x = torch.randn(5, 48)
    with lora_disabled(model):
        original = model.proj(x)
    torch.testing.assert_close(model.proj(x), original, atol=1e-5, rtol=1e-5)
    optimizer = torch.optim.Adam(parameters, lr=0.02)
    target = torch.randn(5, 64)
    for _ in range(4):
        optimizer.zero_grad()
        nn.functional.mse_loss(model.proj(x), target).backward()
        optimizer.step()
    trained = model.proj(x)
    assert not torch.allclose(trained, original)
    torch.testing.assert_close(model.proj.base.weight, base)
    # the fast forward equals a linear layer whose weight carries the described change
    weight = base + model.proj.delta_weight()
    if model.proj.dora_scale is not None:
        weight = weight * (model.proj.dora_scale / weight.norm(dim=0, keepdim=True))
    torch.testing.assert_close(trained, nn.functional.linear(x, weight, model.proj.base.bias), atol=1e-4, rtol=1e-4)
    path = tmp_path / "a.safetensors"
    save_lora(model, path)
    again, _, _ = _build(spec)
    assert load_lora(again, path) == 1
    torch.testing.assert_close(again.proj(x), trained, atol=2e-2, rtol=2e-2)  # files hold bf16
    assert load_file(str(path))


def test_loading_another_algorithm_says_what_is_wrong(tmp_path) -> None:
    model, _, _ = _build(AdapterSpec("LoHa"))
    save_lora(model, tmp_path / "a.safetensors")
    other, _, _ = _build(AdapterSpec("LoKr"))
    with pytest.raises(RuntimeError, match="lokr"):
        load_lora(other, tmp_path / "a.safetensors")


def test_lokr_is_much_smaller_than_lora() -> None:
    _, _, lora = _build(AdapterSpec("LoRA"), rank=8)
    _, _, lokr = _build(AdapterSpec("LoKr"), rank=64)
    assert sum(p.numel() for p in lokr) < sum(p.numel() for p in lora) / 4
