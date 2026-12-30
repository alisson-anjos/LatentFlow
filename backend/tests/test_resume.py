from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from latentflow.models.common.lora import inject_lora, load_lora, save_lora
from latentflow.training.resume import find_resume_point, load_optimizer


def _setup():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8))
    parameters = inject_lora(model, ["0"], 4, 4.0)
    return model, torch.optim.AdamW(parameters, lr=0.1)


def test_a_run_continues_from_its_folder(tmp_path: Path) -> None:
    model, optimizer = _setup()
    x = torch.randn(4, 8)
    model(x).pow(2).mean().backward()
    optimizer.step()
    save_lora(model, tmp_path / "x_step000002.safetensors")
    save_lora(model, tmp_path / "x.safetensors")
    (tmp_path / "run_summary.json").write_text(json.dumps({"lora": "x.safetensors", "steps": 5}))
    torch.save({"step": 5, "optimizer_state_dict": optimizer.state_dict()}, tmp_path / "latest_optimizer_state.pt")
    point = find_resume_point(tmp_path)
    assert point.step == 5 and point.weights.name == "x.safetensors" and point.optimizer_state is not None
    assert find_resume_point(tmp_path / "x_step000002.safetensors").optimizer_state is None
    fresh, other = _setup()
    load_lora(fresh, point.weights)
    load_optimizer(other, point.optimizer_state)
    torch.testing.assert_close(fresh(x), model(x), atol=2e-2, rtol=2e-2)
    assert other.state_dict()["state"]


def test_unknown_checkpoints_are_explained(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="no checkpoint"):
        find_resume_point(tmp_path)
    model, _ = _setup()
    save_lora(model, tmp_path / "alone.safetensors")
    with pytest.raises(RuntimeError, match="Continue From LoRA"):
        find_resume_point(tmp_path / "alone.safetensors")
