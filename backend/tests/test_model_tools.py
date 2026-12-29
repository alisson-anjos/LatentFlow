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


def test_sharded_folder_with_stacked_experts_converts_shard_by_shard(tmp_path: Path) -> None:
    import json

    from latentflow.engine.model_tools import convert_model, model_source

    torch.manual_seed(3)
    folder = tmp_path / "hf_model"
    folder.mkdir()
    experts = torch.randn(4, 128, 256)
    first = {"model.layers.0.mlp.experts.gate_up_proj": experts, "model.layers.0.input_layernorm.weight": torch.ones(256)}
    second = {"model.layers.1.self_attn.q_proj.weight": torch.randn(128, 256), "model.embed_tokens.weight": torch.randn(512, 256)}
    save_file(first, str(folder / "model-00001-of-00002.safetensors"))
    save_file(second, str(folder / "model-00002-of-00002.safetensors"))
    index = {"weight_map": {**{k: "model-00001-of-00002.safetensors" for k in first}, **{k: "model-00002-of-00002.safetensors" for k in second}}}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    (folder / "config.json").write_text('{"model_type": "toy"}')
    (folder / "modeling_toy.py").write_text("raise SystemExit")

    source = model_source(str(folder), Path)
    assert source.sharded and len(source.shards) == 2
    out = tmp_path / "out"
    result = convert_model(source, out, "int8 ConvRot (ComfyUI)", "norm, embed", torch.device("cpu"))
    assert result.converted == 2 and result.kept == 2 and result.mean_error < 0.02
    assert (out / "config.json").is_file() and not (out / "modeling_toy.py").exists()
    written = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert written["model.layers.0.mlp.experts.gate_up_proj.weight_scale"] == "model-00001-of-00002.safetensors"
    stored = load_file(str(out / "model-00001-of-00002.safetensors"))
    # ComfyUI's MoEExperts layout: <layer>.weight [E, out, in], weight_scale [E, out, 1], num_experts in the marker
    expert = "model.layers.0.mlp.experts.gate_up_proj"
    assert stored[f"{expert}.weight"].dtype == torch.int8 and stored[f"{expert}.weight_scale"].shape == (4, 128, 1)
    assert json.loads(bytes(stored[f"{expert}.comfy_quant"].tolist()))["num_experts"] == 4
    with DenseModel(out / "model-00001-of-00002.safetensors") as model:
        assert sorted(model.names()) == sorted([f"{expert}.weight", "model.layers.0.input_layernorm.weight"])
        back = model.tensor(f"{expert}.weight", torch.device("cpu"))
    assert float((back - experts).norm() / experts.norm()) < 0.02
    with pytest.raises(RuntimeError, match="folder"):
        convert_model(source, tmp_path / "x.safetensors", "fp8 e4m3", "", torch.device("cpu"))


def test_model_source_takes_a_lone_file(tmp_path: Path) -> None:
    from latentflow.engine.model_tools import model_source

    _model(tmp_path / "m.safetensors")
    source = model_source(str(tmp_path / "m.safetensors"), Path)
    assert not source.sharded and source.shards == (tmp_path / "m.safetensors",)
    with pytest.raises(RuntimeError, match="not a file"):
        model_source(str(tmp_path / "missing.safetensors"), Path)


def test_nvfp4_conversion_reads_back_for_odd_and_stacked_weights(tmp_path: Path) -> None:
    from latentflow.models.common.comfy_files import from_tiled, to_tiled

    scales = torch.randn(200, 9)
    assert torch.equal(from_tiled(to_tiled(scales), 200, 9), scales)
    torch.manual_seed(1)
    weights = {"a.weight": torch.randn(100, 200), "b.experts.down_proj": torch.randn(3, 128, 256), "c.weight": torch.randn(64, 64)}
    save_file(weights, str(tmp_path / "m.safetensors"))
    result = convert_file(tmp_path / "m.safetensors", tmp_path / "q.safetensors", "nvfp4 (ComfyUI)", "", torch.device("cpu"))
    assert result.converted == 3 and result.bytes_after < result.bytes_before / 3 and result.mean_error < 0.12
    stored = load_file(str(tmp_path / "q.safetensors"))
    assert stored["c.weight"].dtype == torch.uint8 and stored["c.weight"].shape == (64, 32)
    bank = "b.experts.down_proj"  # per expert: packed [E, out, in/2], tiled block scales [E, ...], tensor scales [E]
    assert stored[f"{bank}.weight"].shape == (3, 128, 128) and stored[f"{bank}.weight_scale_2"].shape == (3,)
    assert stored[f"{bank}.weight_scale"].shape == (3, 128, 16)
    with DenseModel(tmp_path / "q.safetensors") as model:
        assert sorted(model.names()) == sorted(["a.weight", f"{bank}.weight", "c.weight"])
        for key, weight in weights.items():
            back = model.tensor(key if key.endswith(".weight") else f"{key}.weight", torch.device("cpu"))
            assert back.shape == weight.shape and float((back - weight).norm() / weight.norm()) < 0.12


def test_single_matrix_3d_tables_stay_in_floating_point(tmp_path: Path) -> None:
    save_file({"pos_embed": torch.randn(1, 256, 128), "blocks.0.attn.weight": torch.randn(128, 256)}, str(tmp_path / "m.safetensors"))
    result = convert_file(tmp_path / "m.safetensors", tmp_path / "q.safetensors", "int8 (ComfyUI)", "", torch.device("cpu"))
    assert result.converted == 1 and load_file(str(tmp_path / "q.safetensors"))["pos_embed"].dtype == torch.float32


def test_hugging_face_layout_quantizes_linear_layers_and_describes_them(tmp_path: Path) -> None:
    import json

    from latentflow.engine.model_tools import convert_model, model_source
    from latentflow.models.common.comfy_files import _E2M1

    torch.manual_seed(2)
    folder = tmp_path / "hf"
    folder.mkdir()
    q = torch.randn(128, 256)
    save_file({"model.layers.0.self_attn.q_proj.weight": q, "model.embed_tokens.weight": torch.randn(300, 256),
               "model.layers.0.mlp.experts.gate_up_proj": torch.randn(2, 128, 256), "model.small.weight": torch.randn(8, 256),
               "model.norm.weight": torch.ones(256)}, str(folder / "model.safetensors"))
    (folder / "config.json").write_text('{"model_type": "toy"}')
    layout = "Hugging Face (compressed-tensors)"
    source = model_source(str(folder), Path)
    with pytest.raises(RuntimeError, match="ConvRot"):
        convert_model(source, tmp_path / "x", "int8 ConvRot (ComfyUI)", "norm", torch.device("cpu"), None, layout)
    result = convert_model(source, tmp_path / "int8", "int8 (ComfyUI)", "norm", torch.device("cpu"), None, layout)
    assert result.converted == 1  # embeddings, expert banks and small layers stay in floating point
    stored = load_file(str(tmp_path / "int8" / "model.safetensors"))
    assert stored["model.layers.0.self_attn.q_proj.weight"].dtype == torch.int8
    assert stored["model.layers.0.self_attn.q_proj.weight_scale"].shape == (128, 1)
    assert stored["model.embed_tokens.weight"].dtype == torch.float32 and "model.layers.0.mlp.experts.gate_up_proj" in stored
    config = json.loads((tmp_path / "int8" / "config.json").read_text())["quantization_config"]
    assert config["quant_method"] == "compressed-tensors" and config["format"] == "int-quantized"
    assert "model.small" in config["ignore"] and any("embed" in item for item in config["ignore"])

    convert_model(source, tmp_path / "fp4", "nvfp4 (ComfyUI)", "norm", torch.device("cpu"), None, layout)
    stored = load_file(str(tmp_path / "fp4" / "model.safetensors"))
    packed, scale = stored["model.layers.0.self_attn.q_proj.weight_packed"], stored["model.layers.0.self_attn.q_proj.weight_scale"]
    assert packed.shape == (128, 128) and scale.shape == (128, 16) and scale.dtype == torch.float8_e4m3fn
    table = torch.tensor(_E2M1)
    codes = torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(128, 256)  # low nibble first
    values = table[codes.long()].reshape(128, 16, 16) * scale.float()[:, :, None]
    back = values.reshape(128, 256) / stored["model.layers.0.self_attn.q_proj.weight_global_scale"]
    assert float((back - q).norm() / q.norm()) < 0.12


def test_comfy_grouped_a8_quantize_chunked_matches_apply_grid() -> None:
    pytest.importorskip("comfy_kitchen")
    from latentflow.engine.model_tools import grids
    from latentflow.engine.model_tools.quantize import apply_grid

    torch.manual_seed(7)
    cpu = torch.device("cpu")
    for shape in ((128, 512), (4, 128, 512)):
        weight = torch.randn(*shape, dtype=torch.bfloat16)
        grid_ref = grids.ComfyGroupedA8(4)
        ref_stored, ref_back = apply_grid(weight, grid_ref)
        ref_err = float((ref_back - weight.float()).norm() / weight.float().norm().clamp(min=1e-12))

        grid_chunk = grids.ComfyGroupedA8(4)
        chunk_stored, chunk_err = grid_chunk.quantize_chunked(weight, cpu)

        assert set(chunk_stored.tensors.keys()) == set(ref_stored.tensors.keys())
        for key in ref_stored.tensors:
            assert torch.equal(chunk_stored.tensors[key], ref_stored.tensors[key]), f"mismatch on {key} for {shape}"
        assert chunk_stored.description == ref_stored.description
        assert abs(chunk_err - ref_err) < 1e-5


def test_magi2_style_shards_skip_fp32_and_join_single_file(tmp_path: Path) -> None:
    pytest.importorskip("comfy_kitchen")
    import json

    from latentflow.engine.model_tools.single_file import _header, join_shards

    torch.manual_seed(11)
    shard1 = {
        "post_adapter.final_linear_audio.weight": torch.randn(64, 256, dtype=torch.float32),
        "block.layers.0.attention.linear_g.weight": torch.randn(64, 256, dtype=torch.float32),
        "block.layers.0.mhc_attn.proj.weight": torch.randn(24, 256, dtype=torch.float32),
        "block.layers.0.attention.linear_proj.weight": torch.randn(128, 256, dtype=torch.bfloat16),
    }
    shard2 = {
        "block.layers.2.mlp.moe_mlp.router.weight": torch.randn(64, 256, dtype=torch.float32),
        "block.layers.2.mlp.moe_mlp.W_gate_up": torch.randn(4, 128, 512, dtype=torch.bfloat16),
        "block.layers.2.mlp.moe_mlp.W_down": torch.randn(4, 128, 512, dtype=torch.bfloat16),
    }
    s1, s2 = tmp_path / "s1.safetensors", tmp_path / "s2.safetensors"
    o1, o2 = tmp_path / "o1.safetensors", tmp_path / "o2.safetensors"
    save_file(shard1, str(s1))
    save_file(shard2, str(s2))

    r1 = convert_file(s1, o1, "W4A8 int", device=torch.device("cpu"))
    r2 = convert_file(s2, o2, "W4A8 int", device=torch.device("cpu"))
    assert r1.converted == 1 and r1.kept == 3
    assert r2.converted == 2 and r2.kept == 1

    single = tmp_path / "magi2_joined.safetensors"
    size = join_shards([o1, o2], single, remove=True, metadata={"base_model": "sand-ai/MAGI-2"})
    assert size == single.stat().st_size and not o1.exists() and not o2.exists()

    hdr, _ = _header(single)
    for k in (
        "post_adapter.final_linear_audio.weight",
        "block.layers.0.attention.linear_g.weight",
        "block.layers.0.mhc_attn.proj.weight",
        "block.layers.2.mlp.moe_mlp.router.weight",
    ):
        assert hdr[k]["dtype"] == "F32", f"{k} should remain F32"

    stored = load_file(str(single))
    marker = json.loads(bytes(stored["block.layers.2.mlp.moe_mlp.W_gate_up.comfy_quant"].tolist()))
    assert marker["format"] == "asym_w4a8_int8" and marker["num_experts"] == 4
    with DenseModel(single) as model:
        back = model.tensor("block.layers.0.attention.linear_proj.weight", torch.device("cpu"))
        assert back.shape == (128, 256) and torch.isfinite(back).all()


@pytest.mark.parametrize("fmt", ["QuIP# E8P 2-bit", "QTIP TCQ 2-bit"])
def test_2bit_formats_round_trip_through_dense_model(tmp_path: Path, fmt: str) -> None:
    """3D stacked MoE expert banks use pure PyTorch (no comfy_kitchen needed)."""
    torch.manual_seed(17)
    experts = torch.randn(4, 64, 256, dtype=torch.bfloat16)
    src = tmp_path / "src_2bit.safetensors"
    dst = tmp_path / f"out_{fmt.replace(' ', '_').replace('#', '')}.safetensors"
    save_file({"blk.moe.experts": experts}, str(src))

    result = convert_file(src, dst, fmt, device=torch.device("cpu"))
    assert result.converted == 1 and result.kept == 0
    assert result.bytes_after < result.bytes_before / 4

    with DenseModel(dst) as model:
        assert model.names() == ["blk.moe.experts.weight"]
        back_exp = model.tensor("blk.moe.experts.weight", torch.device("cpu"))
    assert back_exp.shape == experts.shape and torch.isfinite(back_exp).all()
    assert float((back_exp - experts.float()).norm() / experts.float().norm()) < 0.55


@pytest.mark.parametrize("fmt", ["QuIP# E8P 2-bit", "QTIP TCQ 2-bit"])
def test_2bit_hybrid_2d_w4a8_round_trip(tmp_path: Path, fmt: str) -> None:
    """Hybrid 2D dense/attention layers stay W4A8 (requires optional comfy_kitchen)."""
    pytest.importorskip("comfy_kitchen")
    torch.manual_seed(19)
    linear = torch.randn(64, 256, dtype=torch.bfloat16)
    src = tmp_path / "src_2bit_2d.safetensors"
    dst = tmp_path / f"out_2d_{fmt.replace(' ', '_').replace('#', '')}.safetensors"
    save_file({"blk.attn.weight": linear}, str(src))

    result = convert_file(src, dst, fmt, device=torch.device("cpu"))
    assert result.converted == 1 and result.kept == 0

    with DenseModel(dst) as model:
        assert model.names() == ["blk.attn.weight"]
        back_lin = model.tensor("blk.attn.weight", torch.device("cpu"))
    assert back_lin.shape == linear.shape and torch.isfinite(back_lin).all()
    assert float((back_lin - linear.float()).norm() / linear.float().norm()) < 0.25


def test_dynamic_124_qtip_round_trips_through_dense_model(tmp_path: Path) -> None:
    pytest.importorskip("comfy_kitchen")
    torch.manual_seed(23)
    experts = torch.randn(8, 64, 256, dtype=torch.bfloat16)
    src = tmp_path / "src_dyn124.safetensors"
    dst = tmp_path / "out_dyn124.safetensors"
    save_file({"blk.moe.experts": experts}, str(src))

    result = convert_file(src, dst, "Dynamic {1,2,4}-bit QTIP", device=torch.device("cpu"))
    assert result.converted == 1 and result.kept == 0
    assert result.bytes_after < result.bytes_before / 4

    with DenseModel(dst) as model:
        assert model.names() == ["blk.moe.experts.weight"]
        back = model.tensor("blk.moe.experts.weight", torch.device("cpu"))
    assert back.shape == experts.shape and torch.isfinite(back).all()
    assert float((back - experts.float()).norm() / experts.float().norm()) < 0.55


