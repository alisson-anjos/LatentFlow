"""Issue #7: the live Model Architect view follows a Clone Existing Architecture node set to a .safetensors file."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file

from latentflow.architect.graph_inspect import inspect_graph, resolve_graph_blueprints
from latentflow.architect.presets import CLONE_PRESET_NAMES, clone_preset_blueprint, describe_safetensors
from latentflow.architect.blueprint import inspect_blueprint


def _convnext(path: Path, widths=(32, 64)) -> int:
    """A tiny ConvNeXt-like network (no attention): stem, depthwise blocks, downsampling and linear heads."""
    t: dict[str, torch.Tensor] = {"detector.downsample_layers.0.0.weight": torch.zeros(widths[0], 3, 4, 4)}
    for s, w in enumerate(widths):
        for b in range(2):
            pre = f"detector.stages.{s}.{b}"
            t[f"{pre}.dwconv.weight"] = torch.zeros(w, 1, 7, 7)
            t[f"{pre}.pwconv1.weight"] = torch.zeros(4 * w, w)
            t[f"{pre}.pwconv2.weight"] = torch.zeros(w, 4 * w)
    t["detector.downsample_layers.1.1.weight"] = torch.zeros(widths[1], widths[0], 2, 2)
    t["detector.fc_kp.weight"] = torch.zeros(63, widths[-1])
    save_file(t, str(path))
    return sum(v.numel() for v in t.values())


def _clone(path: str, mode: str = "safetensors_file") -> list[dict]:
    return [{"id": "clone", "type": "arch_clone",
             "params": {"source_mode": mode, "safetensors_path": path, "scale": "full", "name": "Mine"}},
            {"id": "compile", "type": "arch_compile", "params": {}}]


EDGES = [{"source": "clone", "target": "compile"}]


def test_the_live_view_uses_the_file_and_reports_what_it_really_holds(tmp_path: Path) -> None:
    file = tmp_path / "extractor.safetensors"
    real = _convnext(file)
    result = inspect_graph(_clone(str(file)), EDGES)
    assert result["issues"] == []
    arch = result["architectures"][0]
    assert arch["node_id"] == "compile" and arch["blueprint"]["name"] == "Mine"
    assert arch["blueprint"]["source_preset"] == "safetensors:extractor.safetensors"
    assert arch["blueprint"]["modality"] == "unet" and arch["blueprint"]["stem"]["in_channels"] == 3
    assert arch["source_file"] == {"file": "extractor.safetensors", "tensors": 15, "params_m": round(real / 1e6, 2),
                                   "exact": False}
    flux = inspect_blueprint(clone_preset_blueprint(CLONE_PRESET_NAMES[0], scale="full"))["total_params_m"]
    assert arch["summary"]["total_params_m"] != flux


def test_a_missing_file_is_an_issue_and_never_a_stand_in_preset(tmp_path: Path) -> None:
    result = inspect_graph(_clone(str(tmp_path / "missing.safetensors")), EDGES)
    assert result["architectures"] == []
    assert result["issues"][0]["node_id"] == "clone" and "not found" in result["issues"][0]["message"]
    assert resolve_graph_blueprints(_clone(""), EDGES) == []


def test_presets_are_unchanged_and_carry_no_source_file() -> None:
    arch = resolve_graph_blueprints(_clone("", mode="built_in_preset"), EDGES)[0]
    assert "source_file" not in arch
    expected = clone_preset_blueprint(CLONE_PRESET_NAMES[0], scale="full")
    expected.name = "Mine"
    assert arch["summary"] == inspect_blueprint(expected)


def test_a_rewritten_file_is_read_again(tmp_path: Path) -> None:
    file = tmp_path / "m.safetensors"
    _convnext(file, widths=(32, 64))
    first = inspect_graph(_clone(str(file)), EDGES)["architectures"][0]["source_file"]
    _convnext(file, widths=(64, 128, 256))
    second = inspect_graph(_clone(str(file)), EDGES)["architectures"][0]["source_file"]
    assert second["tensors"] > first["tensors"] and second["params_m"] > first["params_m"]


def test_a_latentflow_export_is_exact(tmp_path: Path) -> None:
    import json

    bp = clone_preset_blueprint(CLONE_PRESET_NAMES[0], scale="nano (~3M)")
    file = tmp_path / "own.safetensors"
    save_file({"w": torch.zeros(2, 2)}, str(file), metadata={"lf_architect_blueprint": json.dumps(bp.model_dump())})
    assert describe_safetensors(file)["exact"] is True
    arch = inspect_graph(_clone(str(file)), EDGES)["architectures"][0]
    assert arch["source_file"]["exact"] is True and arch["blueprint"]["stacks"] == bp.model_dump()["stacks"]
