from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from latentflow.models.common.comfy_files import ComfyFile, from_tiled
from latentflow.models.common.downloads import fetch_file, fetch_folder


def _marker(**description) -> torch.Tensor:
    return torch.frombuffer(bytearray(json.dumps(description).encode()), dtype=torch.uint8).clone()


def test_scaled_fp8_and_nvfp4_are_expanded(tmp_path: Path) -> None:
    weight = torch.tensor([[1.0, -2.0]]).to(torch.float8_e4m3fn)
    packed = torch.full((16, 8), 0x2F, dtype=torch.uint8)  # codes 2 (1.0) and 15 (-6.0)
    blocks = torch.ones(128, 4).to(torch.float8_e4m3fn).reshape(128, 4)
    save_file({"a.weight": weight, "a.weight_scale": torch.tensor(0.5), "b.weight": packed, "b.weight_scale": blocks,
               "b.weight_scale_2": torch.tensor(2.0), "b.comfy_quant": _marker(format="nvfp4")}, str(tmp_path / "m.safetensors"))
    file = ComfyFile(tmp_path / "m.safetensors")
    assert sorted(file.names()) == ["a.weight", "b.weight"]
    torch.testing.assert_close(file.tensor("a.weight"), torch.tensor([[0.5, -1.0]]))
    expanded = file.tensor("b.weight")
    assert expanded.shape == (16, 16) and expanded[0, :2].tolist() == [2.0, -12.0]


def test_tiled_scales_are_a_permutation() -> None:
    values = torch.arange(256 * 8)
    assert sorted(from_tiled(values, 256, 8).flatten().tolist()) == values.tolist()


def test_unknown_formats_are_refused(tmp_path: Path) -> None:
    save_file({"a.weight": torch.zeros(2, 2), "a.comfy_quant": _marker(format="mxfp4")}, str(tmp_path / "m.safetensors"))
    with pytest.raises(RuntimeError, match="mxfp4"):
        ComfyFile(tmp_path / "m.safetensors")


def test_local_files_stand_in_for_downloads(tmp_path: Path, monkeypatch) -> None:
    weights = tmp_path / "w.safetensors"
    save_file({"a": torch.zeros(1)}, str(weights))
    (tmp_path / "map.json").write_text(json.dumps({"org/toy": {"vae/model.safetensors": str(weights), "text_encoder": str(weights)}}))
    monkeypatch.setenv("LATENTFLOW_LOCAL_FILES", str(tmp_path / "map.json"))
    assert fetch_file("org/toy", "vae/model.safetensors") == weights
    folder = fetch_folder("org/toy", ["text_encoder/*.safetensors"])
    assert [f.resolve() for f in (folder / "text_encoder").glob("*.safetensors")] == [weights.resolve()]


def test_fused_qwen_image_mlps_are_split(tmp_path: Path) -> None:
    from torch import nn

    from latentflow.models.common.weights import build_and_load
    from latentflow.models.qwen_image21.weights import split_fused_mlp

    weight = torch.arange(8.0).reshape(4, 2)
    save_file({"mlp.gate_up.weight": weight}, str(tmp_path / "m.safetensors"))

    def factory() -> nn.Module:
        return nn.ModuleDict({"mlp": nn.ModuleDict({"gate_layer": nn.Linear(2, 2, bias=False), "proj": nn.Linear(2, 2, bias=False)})})

    model = build_and_load(factory, [tmp_path / "m.safetensors"], torch.device("cpu"), torch.float32, convert=split_fused_mlp)
    torch.testing.assert_close(model["mlp"]["gate_layer"].weight, weight[:2])
    torch.testing.assert_close(model["mlp"]["proj"].weight, weight[2:])


@pytest.mark.parametrize("smoothed", [False, True])
def test_nvfp4_layers_can_stay_packed(tmp_path: Path, smoothed: bool) -> None:
    from torch import nn

    from latentflow.models.common.nvfp4 import LEAVES, use_nvfp4_layers
    from latentflow.models.common.weights import build_and_load

    packed = torch.randint(0, 255, (16, 8), dtype=torch.uint8)
    blocks = torch.rand(128, 4).to(torch.float8_e4m3fn)
    state = {"a.weight": packed, "a.weight_scale": blocks, "a.weight_scale_2": torch.tensor(0.5), "a.comfy_quant": _marker(format="nvfp4")}
    save_file(state, str(tmp_path / "plain.safetensors"))
    plain = ComfyFile(tmp_path / "plain.safetensors").tensor("a.weight")
    pre = torch.linspace(0.5, 3.0, 14)
    if smoothed:
        state["a.pre_quant_scale"] = pre
    save_file(state, str(tmp_path / "m.safetensors"))
    expanded = plain[:, :14] * pre if smoothed else plain[:, :14]

    def convert(name: str, tensor):
        layer, _, leaf = name.rpartition(".")
        return f"{layer}.{LEAVES[leaf]}", tensor

    model = build_and_load(lambda: use_nvfp4_layers(nn.ModuleDict({"a": nn.Linear(14, 10, bias=False)}), {"a"}, {"a"} if smoothed else set()),
                           [tmp_path / "m.safetensors"], torch.device("cpu"), torch.float32, convert=convert,
                           native=lambda n: True, keep=("nvfp4",))
    x = torch.randn(3, 14)
    torch.testing.assert_close(model["a"](x), x @ expanded[:10].T)


def test_awq_input_scales_are_part_of_the_expanded_weight(tmp_path: Path) -> None:
    packed = torch.full((16, 8), 0x22, dtype=torch.uint8)  # every value 1.0
    pre = torch.arange(1.0, 17.0)
    save_file({"a.weight": packed, "a.weight_scale": torch.ones(128, 4).to(torch.float8_e4m3fn), "a.weight_scale_2": torch.tensor(1.0),
               "a.pre_quant_scale": pre, "a.comfy_quant": _marker(format="nvfp4")}, str(tmp_path / "m.safetensors"))
    file = ComfyFile(tmp_path / "m.safetensors")
    assert file.names() == ["a.weight"]
    torch.testing.assert_close(file.tensor("a.weight")[3], pre)


def test_checkpoint_keys_prefers_file_order():
    from latentflow.models.common.comfy_files import checkpoint_keys

    class LegacyReader:
        def keys(self):
            return ["a", "z"]

    class Reader(LegacyReader):
        def offset_keys(self):
            return ["z", "a"]

    assert checkpoint_keys(Reader()) == ["z", "a"]
    assert checkpoint_keys(LegacyReader()) == ["a", "z"]
