from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from latentflow.models.common.lora import inject_lora, load_lora, save_lora


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.ModuleDict({"blocks": nn.ModuleList([nn.ModuleDict({"qkv": nn.Linear(8, 8, bias=False)})])})


def test_lora_and_dora_start_as_identity_learn_and_round_trip(tmp_path: Path) -> None:
    x = torch.randn(3, 8)
    for dora in (False, True):
        model = _model()
        layer = lambda m: m["blocks"][0]["qkv"]
        before = layer(model)(x)
        trainable = inject_lora(model, [r"qkv"], rank=4, alpha=4, adapter=dora)
        assert torch.allclose(layer(model)(x), before, atol=1e-5)
        assert all(not p.requires_grad for n, p in model.named_parameters() if ".base." in n)
        optimizer = torch.optim.SGD(trainable, lr=0.1)
        layer(model)(x).pow(2).mean().backward()
        optimizer.step()
        after = layer(model)(x)
        assert not torch.allclose(after, before)
        path = tmp_path / f"{dora}.safetensors"
        save_lora(model, path)
        fresh = _model()
        inject_lora(fresh, [r"qkv"], rank=4, alpha=4, adapter=dora)
        assert load_lora(fresh, path) == 1
        assert torch.allclose(layer(fresh)(x), after, atol=2e-2)  # saved in bf16
