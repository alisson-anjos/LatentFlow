from __future__ import annotations

import os
import pickle
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from latentflow.engine.model_formats import describe
from latentflow.main import app


def test_safetensors_structure_metadata_and_adapter(tmp_path: Path) -> None:
    file = tmp_path / "a.safetensors"
    save_file({"diffusion_model.blocks.10.attn.lora_down.weight": torch.zeros(4, 8),
               "diffusion_model.blocks.2.attn.lora_down.weight": torch.zeros(4, 8),
               "diffusion_model.blocks.2.attn.lora_up.weight": torch.zeros(8, 4),
               "diffusion_model.blocks.2.attn.alpha": torch.tensor(4.0)},
              str(file), metadata={"base_model": "toy", "config": '{"layers": 2}'})
    info = describe(file)
    assert info["kind"] == "LoRA adapter" and info["adapter"] == {"layers": 2, "ranks": [4], "dora": False, "alpha_stored": True}
    assert info["parameters"] == 97 and info["dtypes"]["F32"]["bytes"] == 97 * 4
    assert info["metadata"] == {"base_model": "toy", "config": {"layers": 2}}
    assert info["tensors"][-1]["name"].split(".")[2] == "10"  # numbers sort as numbers


def test_pytorch_checkpoint(tmp_path: Path) -> None:
    file = tmp_path / "state.pt"
    torch.save({"step": 7, "model": {"layer.weight": torch.zeros(3, 5, dtype=torch.bfloat16)}}, file)
    info = describe(file)
    assert info["tensors"] == [{"name": "model.layer.weight", "dtype": "BF16", "shape": [3, 5], "parameters": 15, "bytes": 30}]
    assert info["metadata"]["step"] == 7


class _Hostile:
    def __init__(self, target: str) -> None:
        self.target = target

    def __reduce__(self):
        return (os.system, (f"touch {self.target}",))


def test_a_hostile_checkpoint_runs_nothing(tmp_path: Path) -> None:
    proof = tmp_path / "ran"
    file = tmp_path / "bad.pt"
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("bad/data.pkl", pickle.dumps({"x": _Hostile(str(proof))}, protocol=2))
    describe(file)
    assert not proof.exists()


def test_numpy_and_gguf(tmp_path: Path) -> None:
    np.savez(tmp_path / "a.npz", first=np.zeros((2, 3), dtype=np.float32))
    assert describe(tmp_path / "a.npz")["tensors"][0]["bytes"] == 24
    text = lambda s: struct.pack("<Q", len(s)) + s.encode()
    body = b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + text("general.name") + struct.pack("<I", 8) + text("toy")
    body += text("w") + struct.pack("<I", 2) + struct.pack("<QQ", 64, 2) + struct.pack("<I", 8) + struct.pack("<Q", 0)
    (tmp_path / "m.gguf").write_bytes(body)
    info = describe(tmp_path / "m.gguf")
    assert info["metadata"]["general.name"] == "toy" and info["tensors"][0] == {"name": "w", "dtype": "Q8_0", "shape": [2, 64], "parameters": 128, "bytes": 136}


def test_onnx_graph(tmp_path: Path) -> None:
    def number(value: int) -> bytes:
        out = b""
        while True:
            byte, value = value & 127, value >> 7
            out += bytes([byte | (128 if value else 0)])
            if not value:
                return out

    field = lambda n, payload: number(n << 3 | 2) + number(len(payload)) + payload
    scalar = lambda n, value: number(n << 3) + number(value)
    weight = scalar(1, 4) + scalar(1, 2) + scalar(2, 1) + field(8, b"w") + field(9, bytes(32))
    graph = field(1, field(4, b"MatMul")) + field(5, weight)
    (tmp_path / "m.onnx").write_bytes(scalar(1, 8) + field(2, b"toy") + field(7, graph))
    info = describe(tmp_path / "m.onnx")
    assert info["metadata"]["operators"] == {"MatMul": 1} and info["tensors"][0]["shape"] == [4, 2]


def test_broken_files_and_paths_outside_the_workspace(tmp_path: Path) -> None:
    broken = tmp_path / "b.safetensors"
    broken.write_bytes(b"nope")
    with pytest.raises(ValueError):
        describe(broken)
    client = TestClient(app)
    assert client.get("/api/model-files/inspect", params={"path": "../README.md"}).status_code in (401, 404)
