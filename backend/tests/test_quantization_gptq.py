"""Integer W·A formats, the grids GPTQ rounds with, GPTQ itself and calibrated conversion of a tiny language model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from latentflow.engine.model_tools import DenseModel, convert_file, convert_model, model_source
from latentflow.engine.model_tools import grids
from latentflow.engine.model_tools.gptq import Hessian, gptq, rotate_hessian
from latentflow.engine.model_tools.quantize import apply_grid, make_grid
from latentflow.models.common.convrot import rotate_groups

COMFY = "ComfyUI / LatentFlow"
HF = "Hugging Face (compressed-tensors)"


def _kitchen() -> None:
    pytest.importorskip("comfy_kitchen")


def _weight(rows: int = 96, columns: int = 512, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(rows, columns) * 0.02


@pytest.mark.parametrize("format", ["W8A8 int", "W6A8 int", "W5A8 int", "W4A8 int", "W3A8 int", "W4A4 int ConvRot"])
def test_every_comfy_integer_format_reads_back_what_was_rounded(tmp_path: Path, format: str) -> None:
    if format != "W8A8 int" and format != "W4A4 int ConvRot":
        _kitchen()
    weight = _weight()
    stored, back = apply_grid(weight, make_grid(format, COMFY, weight))
    out = {f"blocks.0.attn.{k}": v for k, v in stored.tensors.items()}
    out["blocks.0.attn.comfy_quant"] = grids.marker(stored.description)
    save_file(out, str(tmp_path / "q.safetensors"))
    with DenseModel(tmp_path / "q.safetensors") as model:
        read = model.tensor("blocks.0.attn.weight", torch.device("cpu"))
    assert torch.allclose(read, back, atol=1e-6, rtol=1e-4)
    bits = 8 if format == "W8A8 int" else int(format[1])
    limit = 0.16 if format == "W4A4 int ConvRot" else {8: 0.01, 6: 0.03, 5: 0.06, 4: 0.12, 3: 0.25}[bits]
    assert float((back - weight).norm() / weight.norm()) < limit  # W4A4: 15 levels with one scale per row


def test_comfy_kitchen_dequantizes_our_grouped_files_to_the_same_values() -> None:
    _kitchen()
    from comfy_kitchen.backends.eager.w4a8_int8 import dequantize_w4a8_int8_weight

    weight = _weight()
    for bits in (3, 4, 5, 6):
        stored, back = apply_grid(weight, grids.ComfyGroupedA8(bits))
        t = stored.tensors
        theirs = dequantize_w4a8_int8_weight(t["weight"], t["weight_s_rel"], t["weight_s_channel"],
                                             t.get("weight_codebook"), None, 16, 256, torch.float32)
        assert torch.allclose(theirs, back, atol=1e-6, rtol=1e-4), bits


def test_gptq_changes_the_outputs_less_than_rounding_to_nearest() -> None:
    torch.manual_seed(1)
    inputs = torch.randn(4096, 256) @ (torch.eye(256) + 0.3 * torch.randn(256, 256))  # correlated features
    weight = _weight(64, 256)
    hessian = Hessian(256, torch.device("cpu"))
    hessian.add(inputs)
    for grid in (grids.UniformGrid(-7, 7, 32), grids.Nvfp4Grid(), grids.ComfyInt8(False)):
        grid.fit(weight)
        nearest = grid.round(weight, torch.arange(256))
        chosen = gptq(weight, hessian.matrix, grid)
        assert torch.equal(grid.round(chosen, torch.arange(256)), chosen)  # every value is representable
        error = lambda q: float(((inputs @ (q - weight).t()).norm()))  # noqa: E731
        assert error(chosen) < error(nearest) * 0.9, type(grid).__name__


def test_gptq_in_the_rotated_basis_matches_the_rotated_hessian() -> None:
    torch.manual_seed(2)
    inputs = torch.randn(2048, 256)
    hessian = Hessian(256, torch.device("cpu"))
    hessian.add(inputs)
    rotated = Hessian(256, torch.device("cpu"))
    rotated.add(rotate_groups(inputs, 256))
    assert torch.allclose(rotate_hessian(hessian.matrix, 256), rotated.matrix, atol=1e-3)


def test_a_stack_of_experts_is_solved_with_one_hessian_each() -> None:
    torch.manual_seed(3)
    bank = torch.randn(4, 64, 128) * 0.02
    hessians = []
    for expert in range(4):
        h = Hessian(128, torch.device("cpu"))
        h.add(torch.randn(512, 128) * (expert + 1))
        hessians.append(h.matrix)
    grid = grids.UniformGrid(-7, 7, 32)
    grid.fit(bank.reshape(-1, 128))
    chosen = gptq(bank, torch.stack(hessians), grid, act_order=False)
    assert chosen.shape == bank.shape
    alone = grids.UniformGrid(-7, 7, 32)
    alone.fit(bank.reshape(-1, 128))
    one = gptq(bank[2], hessians[2], _Rows(alone, slice(128, 192)), act_order=False)
    assert torch.allclose(chosen[2], one, atol=1e-6)


class _Rows(grids.Grid):
    """The rows of a grid that belong to one expert."""

    def __init__(self, grid: grids.Grid, rows: slice) -> None:
        self.grid, self.rows = grid, rows

    def round(self, columns, index, rows=slice(None)):
        return self.grid.round(columns, index, self.rows)


def test_hugging_face_int4_packs_eight_codes_per_word_and_describes_activations(tmp_path: Path) -> None:
    weight = _weight(64, 256)
    grid = make_grid("W4A8 int", HF, weight.to(torch.bfloat16))
    stored, back = apply_grid(weight, grid)
    packed, scale = stored.tensors["weight_packed"], stored.tensors["weight_scale"]
    assert packed.dtype == torch.int32 and packed.shape == (64, 32) and scale.shape == (64, 2)
    codes = torch.stack([(packed >> (4 * i)) & 0xF for i in range(8)], dim=-1).reshape(64, 256) - 8
    assert torch.allclose(codes.float() * scale.float().repeat_interleave(128, dim=1), back, atol=1e-6)
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "x"}))
    save_file({"layers.0.proj.weight": weight.to(torch.bfloat16), "layers.0.norm.weight": torch.ones(256)},
              str(folder / "model.safetensors"))
    convert_model(model_source(str(folder), Path), tmp_path / "out", "W4A8 int", "norm", torch.device("cpu"), layout=HF)
    config = json.loads((tmp_path / "out" / "config.json").read_text())["quantization_config"]
    group = config["config_groups"]["group_0"]
    assert config["format"] == "pack-quantized" and group["weights"]["num_bits"] == 4
    assert group["input_activations"]["num_bits"] == 8 and group["input_activations"]["dynamic"] is True


def test_formats_from_before_calibration_write_the_same_bytes(tmp_path: Path) -> None:
    weight = _weight(128, 256)
    save_file({"blocks.0.attn.weight": weight}, str(tmp_path / "m.safetensors"))
    for format in ("int8 ConvRot (ComfyUI)", "int8 (ComfyUI)", "nvfp4 (ComfyUI)"):
        convert_file(tmp_path / "m.safetensors", tmp_path / "q.safetensors", format, "norm", torch.device("cpu"))
        old = load_file(str(tmp_path / "q.safetensors"))
        stored, _ = apply_grid(weight, make_grid(format, COMFY, weight))
        assert torch.equal(old["blocks.0.attn.weight"].view(torch.uint8), stored.tensors["weight"].view(torch.uint8)), format


def test_w4a16_is_refused_for_comfyui_and_calibration_needs_a_folder(tmp_path: Path) -> None:
    save_file({"blocks.0.attn.weight": _weight(64, 256)}, str(tmp_path / "m.safetensors"))
    with pytest.raises(RuntimeError, match="Hugging Face"):
        convert_file(tmp_path / "m.safetensors", tmp_path / "q.safetensors", "W4A16 int", "norm", torch.device("cpu"))
    with pytest.raises(RuntimeError, match="folder"):
        convert_file(tmp_path / "m.safetensors", tmp_path / "q.safetensors", "W4A8 int", "norm", torch.device("cpu"),
                     rounding="GPTQ (calibrated)")


# ------------------------------------------------------------------------------- calibration of a real (tiny) model


def _tiny_moe(folder: Path) -> None:
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(0)
    config = Qwen3MoeConfig(vocab_size=320, hidden_size=256, intermediate_size=512, moe_intermediate_size=256,
                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                            num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1, max_position_embeddings=256,
                            tie_word_embeddings=False)
    model = Qwen3MoeForCausalLM(config).to(torch.bfloat16)
    model.save_pretrained(folder)
    vocabulary = {chr(97 + i): i for i in range(26)} | {"[UNK]": 26}
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocabulary, unk_token="[UNK]"))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Split("", "isolated")
    PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]").save_pretrained(folder)
    assert transformers


def test_gptq_calibrates_linear_layers_and_experts_of_a_language_model(tmp_path: Path) -> None:
    _kitchen()
    from latentflow.engine.model_tools.calibration import CalibrationSettings

    folder = tmp_path / "tiny"
    _tiny_moe(folder)
    text = tmp_path / "text.txt"
    text.write_text("\n\n".join("the quick brown fox jumps over the lazy dog " * 20 for _ in range(20)))
    settings = CalibrationSettings(str(text), samples=8, tokens=64)
    source = model_source(str(folder), Path)
    result = convert_model(source, tmp_path / "out", "W4A8 int", "norm, embed, lm_head, mlp.gate.", torch.device("cpu"),
                           rounding="GPTQ (calibrated)", calibration=settings)
    assert result.converted > 0
    out = {}
    for shard in (tmp_path / "out").glob("*.safetensors"):
        out.update(load_file(str(shard)))
    quantized = [k.removesuffix(".comfy_quant") for k in out if k.endswith(".comfy_quant")]
    # transformers saves this model's experts one matrix each: the calibrated bank is split back into them
    for piece in ("gate_proj", "up_proj", "down_proj"):
        assert sum(f"experts.{e}.{piece}" in k for k in quantized for e in range(4)) == 8, piece  # 4 experts x 2 layers
    assert any("self_attn.q_proj" in k for k in quantized)
    expert = json.loads(bytes(out["model.layers.0.mlp.experts.1.up_proj.comfy_quant"].tolist()))
    assert expert["format"] == "asym_w4a8_int8" and "num_experts" not in expert
    assert out["model.layers.0.mlp.experts.1.up_proj.weight"].shape == (256, 128)
    assert out["model.layers.0.mlp.experts.1.up_proj.weight_s_rel"].shape == (256, 16)
    with DenseModel(next((tmp_path / "out").glob("*.safetensors"))) as model:
        names = model.names()
        assert all(n in names for n in out if n.endswith("q_proj.weight"))
