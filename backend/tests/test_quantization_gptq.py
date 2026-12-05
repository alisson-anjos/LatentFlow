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
    part = gptq(bank[1:3], torch.stack(hessians[1:3]), grid, act_order=False, rows=slice(64, 192))
    assert torch.allclose(part, chosen[1:3], atol=1e-6)  # a pass over some experts rounds with their own rows


def test_a_bank_solved_in_passes_matches_one_pass(monkeypatch) -> None:
    from latentflow.engine.model_tools import calibration

    torch.manual_seed(4)
    bank = torch.nn.Parameter(torch.randn(4, 64, 256) * 0.02)
    results = []
    for step in (4, 1):
        monkeypatch.setattr(calibration, "_experts_per_pass", lambda *_: step)
        target = calibration._Target("experts.gate_up_proj", torch.nn.Parameter(bank.detach().clone()),
                                     grids.ComfyInt8(False), torch.device("cpu"))
        for expert, h in enumerate(target.hessians):
            h.add(torch.randn(256, 256) * (expert + 1))
        results.append(calibration._quantize_target(target, calibration.CalibrationSettings()))
    whole, passes = results
    assert whole.stored.tensors["weight"].shape == passes.stored.tensors["weight"].shape == (4, 64, 256)
    assert abs(whole.error - passes.error) < 0.2 * whole.error  # same rounding up to each pass's own act order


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


@pytest.mark.parametrize("bits", [3, 4, 6])
def test_large_weights_are_fitted_and_packed_in_chunks_like_comfy_kitchen(monkeypatch, bits: int) -> None:
    _kitchen()
    from comfy_kitchen.backends.eager import w4a8_int8 as eager

    weight = rotate_groups(_weight(192, 512, seed=bits), 256)
    monkeypatch.setattr(grids, "_ROW_BUDGET", 64 * 512)  # 64 rows per chunk
    monkeypatch.setattr(eager, "_QUANT_ROW_ELEM_BUDGET", 64 * 512)
    grid = grids.ComfyGroupedA8(bits)
    grid.fit(weight)
    stored = grid.store(grid.round(weight, torch.arange(512)))
    packed, s_rel, s_channel, _, codebook = eager._quantize_w4a8_chunked(
        weight, lambda w, _size: w, 16, 256, True, torch.float8_e4m3fn, True, bits=bits)
    assert torch.equal(stored.tensors["weight_s_rel"].view(torch.uint8), s_rel.view(torch.uint8))
    assert torch.allclose(stored.tensors["weight_s_channel"], s_channel.float())
    assert (codebook is None) == ("weight_codebook" not in stored.tensors)
    # equal codes where the level is unambiguous; where two codes decode alike either is right, so compare values
    from comfy_kitchen.backends.eager.w4a8_int8 import dequantize_w4a8_int8_weight

    t = stored.tensors
    ours = dequantize_w4a8_int8_weight(t["weight"], t["weight_s_rel"], t["weight_s_channel"], t.get("weight_codebook"),
                                       None, 16, 256, torch.float32)
    theirs = dequantize_w4a8_int8_weight(packed, s_rel, s_channel.float(), codebook, None, 16, 256, torch.float32)
    assert torch.allclose(ours, theirs, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_large_embedding_tables_stay_on_the_cpu_while_their_block_runs(monkeypatch) -> None:
    from latentflow.engine.model_tools import calibration

    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.table, self.proj = torch.nn.Embedding(1000, 64), torch.nn.Linear(64, 64)

        def forward(self, ids):
            return self.proj(self.table(ids))

    monkeypatch.setattr(calibration, "_LARGE_TABLE", 1000)
    block, ids = Block(), torch.randint(0, 1000, (2, 8))
    expected = block(ids)
    hooks = calibration.place_block(block, torch.device("cuda"))
    assert block.table.weight.device.type == "cpu" and block.proj.weight.device.type == "cuda"
    assert torch.allclose(block(ids.cuda()).cpu(), expected, atol=1e-5)
    for hook in hooks:
        hook.remove()


def test_shards_join_into_one_file_without_loading_them(tmp_path: Path) -> None:
    from latentflow.engine.model_tools.single_file import join_folder

    folder = tmp_path / "parts"
    folder.mkdir()
    first = {"a.weight": torch.randn(3, 5), "b.weight": torch.arange(7, dtype=torch.int8)}
    second = {"c.weight": torch.randn(2, 2).to(torch.bfloat16), "d.comfy_quant": torch.tensor([1, 2, 3], dtype=torch.uint8)}
    save_file(first, str(folder / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file(second, str(folder / "model-00002-of-00002.safetensors"))
    size = join_folder(folder, tmp_path / "model.safetensors")
    joined = load_file(str(tmp_path / "model.safetensors"))
    assert not folder.exists() and size == (tmp_path / "model.safetensors").stat().st_size
    assert joined.keys() == first.keys() | second.keys()
    for name, value in {**first, **second}.items():
        assert torch.equal(joined[name], value), name


def test_a_bank_written_for_comfyui_fills_the_transformers_parameter() -> None:
    from latentflow.engine.model_tools.quantized_weights import _write

    bank = torch.nn.Parameter(torch.zeros(2, 4, 3))
    value = torch.randn(2, 4, 3)
    params = {"m.experts.gate_up_proj": bank, "m.experts.down_proj": torch.nn.Parameter(torch.zeros(2, 3, 2))}
    assert _write(params, "m.experts.gate_up_proj.weight", lambda: value) and torch.equal(bank.data, value)
    up = torch.randn(2, 3)
    assert _write(params, "m.experts.1.up_proj.weight", lambda: up) and torch.equal(bank.data[1, 2:], up)
    assert not _write(params, "m.other.weight", lambda: value)


def test_a_quantized_folder_loads_back_into_transformers(tmp_path: Path) -> None:
    from latentflow.engine.model_tools.calibration import load_model

    folder = tmp_path / "tiny"
    _tiny_moe(folder)
    out = tmp_path / "out"
    convert_model(model_source(str(folder), Path), out, "W8A8 int", "norm, embed, lm_head, mlp.gate.", torch.device("cpu"))
    model, tokenizer = load_model(out)
    params = dict(model.named_parameters())
    expected = {}
    for shard in out.glob("*.safetensors"):
        with DenseModel(shard) as source:
            expected.update({k: source.tensor(k, torch.device("cpu")) for k in source.names() if source.file.quantized(k)})
    assert expected and tokenizer("abc")["input_ids"]
    q = next(k for k in expected if k.endswith("self_attn.q_proj.weight"))
    # expanded on the GPU when there is one: the order of operations can move a value by one bf16 step
    assert torch.allclose(params[q].float(), expected[q].to(torch.bfloat16).float(), rtol=1e-2, atol=1e-4)
    up = expected["model.layers.0.mlp.experts.1.up_proj.weight"].to(torch.bfloat16).float()
    bank = params["model.layers.0.mlp.experts.gate_up_proj"]
    assert torch.allclose(bank[1, bank.shape[1] // 2:].float(), up, rtol=1e-2, atol=1e-4)  # into the fused bank


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_model_held_packed_on_the_gpu_matches_one_expanded_at_load(tmp_path: Path) -> None:
    from transformers import AutoModelForCausalLM

    from latentflow.engine.model_tools.calibration import from_pretrained, place_block

    folder = tmp_path / "tiny"
    _tiny_moe(folder)
    out = tmp_path / "out"
    convert_model(model_source(str(folder), Path), out, "W8A8 int", "norm, embed, lm_head, mlp.gate.", torch.device("cpu"))
    cuda = torch.device("cuda")
    expanded = from_pretrained(AutoModelForCausalLM, out, torch.float32).to(cuda).eval()
    held = from_pretrained(AutoModelForCausalLM, out, torch.float32, packed_on=cuda).eval()
    place_block(held, cuda)
    ids = torch.randint(0, 100, (1, 12), device=cuda)
    with torch.no_grad():
        want, got = expanded(ids).logits, held(ids).logits
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)
    assert all(p.numel() == 0 for n, p in held.named_parameters() if n.endswith("q_proj.weight"))  # emptied after use


def test_a_held_bank_expands_only_the_routed_experts() -> None:
    from latentflow.engine.model_tools.quantized_weights import _expand_into

    class Held:
        value = torch.zeros(4, 2, 3)

        def __init__(self) -> None:
            self.asked = None

        def expand(self, experts=None):
            self.asked = experts
            full = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
            return full if experts is None else full[experts]

    held, bank = Held(), torch.nn.Parameter(torch.empty(0))
    _expand_into([(bank, (4, 2, 3), torch.float32, [((), held)])], (torch.randn(5, 3), torch.tensor([[3, 1], [1, 3]])), {})
    assert held.asked.tolist() == [1, 3]
    full = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3)
    assert torch.equal(bank.data[1], full[1]) and torch.equal(bank.data[3], full[3])


def _table_file(tmp_path: Path, monkeypatch) -> tuple[Path, torch.Tensor]:
    from latentflow.engine.model_tools import quantize as quantize_module

    monkeypatch.setattr(quantize_module, "_TABLE_MIN", 64)
    table = torch.randn(40, 16)
    source = tmp_path / "source.safetensors"
    save_file({"model.table_embedding.shard_0.weight": table[:20].contiguous(),
               "model.table_embedding.shard_1.weight": table[20:].contiguous(),
               "model.proj.weight": torch.randn(16, 16)}, str(source))
    folder = tmp_path / "out"
    folder.mkdir()
    quantize_module.convert_file(source, folder / "model.safetensors", "W8A8 int", quantize_module.DEFAULT_SKIP, torch.device("cpu"),
                                 tables="int8 per row")
    return folder, table


class _TableModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.table_embedding = torch.nn.Embedding(40, 16)

    def forward(self, ids):
        return self.model.table_embedding(ids)


def test_embedding_tables_are_written_in_int8_per_row_and_read_back_whole(tmp_path: Path, monkeypatch) -> None:
    from latentflow.engine.model_tools.quantized_weights import fill

    folder, table = _table_file(tmp_path, monkeypatch)
    with DenseModel(folder / "model.safetensors") as written:
        assert written.file.formats["model.table_embedding.shard_0"]["format"] == "int8_tensorwise"  # despite "embed"
        assert written.file.handle.get_tensor("model.table_embedding.shard_0.weight").dtype == torch.int8
        assert written.file.handle.get_tensor("model.table_embedding.shard_0.weight_scale").numel() == 20  # per row
    model = _TableModel()
    assert fill(model, folder, torch.device("cpu")) == 2  # both pieces, joined in order
    cosine = torch.nn.functional.cosine_similarity(model.model.table_embedding.weight.data, table, dim=1)
    assert cosine.min() > 0.9999


def test_a_held_int8_table_is_looked_up_without_being_expanded(tmp_path: Path, monkeypatch) -> None:
    from latentflow.engine.model_tools import calibration
    from latentflow.engine.model_tools.quantized_weights import fill, hold

    folder, _ = _table_file(tmp_path, monkeypatch)
    monkeypatch.setattr(calibration, "_LARGE_TABLE", 100)
    expanded, held = _TableModel(), _TableModel()
    fill(expanded, folder, torch.device("cpu"))
    hold(held, folder, torch.device("cpu"))
    ids = torch.tensor([[0, 19, 20, 39, 5]])
    assert held.model.table_embedding.weight.numel() == 0  # never expanded
    assert torch.allclose(held(ids), expanded(ids), atol=1e-6)


def test_a_single_file_names_the_repository_it_came_from() -> None:
    from latentflow.engine.model_tools.single_file import base_model

    assert base_model("Qwen/Qwen4-35B-A3B") == "Qwen/Qwen4-35B-A3B"
    assert base_model("/cache/hf/models--Qwen--Qwen4-35B-A3B/snapshots/abc123/") == "Qwen/Qwen4-35B-A3B"
    assert base_model("./workspace/models/my_model") is None


def test_a_single_quantized_file_is_read_with_transformers(tmp_path: Path, monkeypatch) -> None:
    from latentflow.engine import platos_key_engine

    file = tmp_path / "model.safetensors"
    save_file({"a.weight": torch.zeros(2, 2)}, str(file), metadata={"base_model": "Org/Model"})
    seen = []
    original = platos_key_engine.resolve_feature_backend

    def resolve(source):
        if source == "Org/Model":
            seen.append(source)
            return "transformers"
        return original(source)

    monkeypatch.setattr(platos_key_engine, "resolve_feature_backend", resolve)
    assert platos_key_engine.resolve_feature_backend(str(file)) == "transformers" and seen == ["Org/Model"]


def test_hyper_connection_streams_are_averaged_to_the_model_width() -> None:
    from latentflow.vlm.features import merge_streams

    state = torch.arange(16.0).reshape(1, 2, 8)  # two tokens, 4 streams of width 2
    merged = merge_streams(state, 2)
    assert merged.shape == (1, 2, 2) and torch.allclose(merged[0, 0], torch.tensor([3.0, 4.0]))
    assert merge_streams(torch.ones(1, 2, 2), 2).shape == (1, 2, 2)
