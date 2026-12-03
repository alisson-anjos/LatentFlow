from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from latentflow.engine.model_tools import DenseModel, ExtractSettings, convert_file, extract_lora, merge_lora, resize_lora


def _model(path: Path, seed: int = 0, change: torch.Tensor | None = None) -> torch.Tensor:
    torch.manual_seed(seed)
    weight = torch.randn(128, 256)
    state = {"blocks.0.attn.weight": weight if change is None else weight + change, "blocks.0.norm.weight": torch.ones(256),
             "blocks.0.other.weight": torch.randn(128, 128)}
    save_file(state, str(path), metadata={"a": "b"})
    return weight


def test_int8_conversion_reads_back_close_and_skips_what_it_should(tmp_path: Path) -> None:
    weight = _model(tmp_path / "m.safetensors")
    result = convert_file(tmp_path / "m.safetensors", tmp_path / "q.safetensors", "int8 ConvRot (ComfyUI)", "norm", torch.device("cpu"))
    assert result.converted == 2 and result.kept == 1 and result.bytes_after < result.bytes_before and result.mean_error < 0.02
    stored = load_file(str(tmp_path / "q.safetensors"))
    assert stored["blocks.0.attn.weight"].dtype == torch.int8 and "blocks.0.attn.comfy_quant" in stored
    with DenseModel(tmp_path / "q.safetensors") as model:
        assert sorted(model.names()) == ["blocks.0.attn.weight", "blocks.0.norm.weight", "blocks.0.other.weight"]
        back = model.tensor("blocks.0.attn.weight", torch.device("cpu"))
    assert float((back - weight).norm() / weight.norm()) < 0.02


def test_extraction_recovers_a_low_rank_change(tmp_path: Path) -> None:
    torch.manual_seed(5)
    change = torch.randn(128, 4) @ torch.randn(4, 256) * 0.05
    _model(tmp_path / "base.safetensors")
    _model(tmp_path / "tuned.safetensors", change=change)
    settings = ExtractSettings("frobenius norm kept", rank=32, threshold=0.99)
    result = extract_lora(tmp_path / "base.safetensors", tmp_path / "tuned.safetensors", tmp_path / "lora.safetensors", settings, torch.device("cpu"))
    assert result.layers == 1 and result.mean_rank <= 4 and result.kept_norm > 0.99
    lora = load_file(str(tmp_path / "lora.safetensors"))
    down, up = lora["diffusion_model.blocks.0.attn.lora_down.weight"].float(), lora["diffusion_model.blocks.0.attn.lora_up.weight"].float()
    assert float((up @ down - change).norm() / change.norm()) < 0.02


def test_merging_an_extracted_lora_rebuilds_the_tuned_model_and_resizing_keeps_it(tmp_path: Path) -> None:
    torch.manual_seed(5)
    change = torch.randn(128, 4) @ torch.randn(4, 256) * 0.05
    weight = _model(tmp_path / "base.safetensors")
    _model(tmp_path / "tuned.safetensors", change=change)
    cpu = torch.device("cpu")
    extract_lora(tmp_path / "base.safetensors", tmp_path / "tuned.safetensors", tmp_path / "lora.safetensors", ExtractSettings(rank=16), cpu)
    resized = resize_lora(tmp_path / "lora.safetensors", tmp_path / "small.safetensors", ExtractSettings("frobenius norm kept", 16, 0.999), cpu)
    assert resized.rank_before == 16 and resized.rank_after <= 4 and resized.kept_norm > 0.999
    merged = merge_lora(tmp_path / "base.safetensors", tmp_path / "small.safetensors", tmp_path / "merged.safetensors", 1.0, cpu)
    assert merged.layers == 1
    result = load_file(str(tmp_path / "merged.safetensors"))["blocks.0.attn.weight"]
    assert float((result - weight - change).norm() / change.norm()) < 0.03
    save_file({"diffusion_model.other.lora_down.weight": torch.zeros(2, 4), "diffusion_model.other.lora_up.weight": torch.zeros(4, 2)},
              str(tmp_path / "wrong.safetensors"))
    with pytest.raises(RuntimeError, match="wrong base model"):
        merge_lora(tmp_path / "base.safetensors", tmp_path / "wrong.safetensors", tmp_path / "x.safetensors", 1.0, cpu)
