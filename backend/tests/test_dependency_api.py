"""The parts of each third-party package the Studio relies on, exercised offline through the Studio's own code.

A new release of a dependency that renames or drops one of them fails here (CI runs this with the locked versions
and with the newest allowed ones), before it reaches a Docker image.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")


def _toy_tokenizer(path: Path) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"[UNK]": 0, "hello": 1, "world": 2, "<|im_start|>": 3, "<|im_end|>": 4, "user": 5, "assistant": 6}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path))
    return path


def test_tokenizers_through_the_native_qwen_tokenizer(tmp_path: Path) -> None:
    from latentflow.models.qwen3_vl.tokenizer import QwenVLTokenizer

    tokenizer = QwenVLTokenizer(_toy_tokenizer(tmp_path / "tokenizer.json"))
    ids = tokenizer.encode("hello world")
    assert ids == [1, 2]
    assert tokenizer.decode(ids) == "hello world"
    assert tokenizer._tokenizer.token_to_id("world") == 2


def test_tokenizer_truncation_api(tmp_path: Path) -> None:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(_toy_tokenizer(tmp_path / "tokenizer.json")))
    tokenizer.enable_truncation(max_length=1)
    assert tokenizer.encode("hello world").ids == [1]


def test_safetensors_save_open_slice_and_metadata(tmp_path: Path) -> None:
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    path = tmp_path / "weights.safetensors"
    tensors = {"a.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4), "b": torch.ones(2, dtype=torch.bfloat16)}
    save_file(tensors, str(path), metadata={"format": "pt", "note": "x"})
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        assert set(handle.keys()) == set(tensors)
        assert handle.metadata()["note"] == "x"
        assert torch.equal(handle.get_tensor("a.weight"), tensors["a.weight"])
        assert torch.equal(handle.get_slice("a.weight")[1:3], tensors["a.weight"][1:3])
        assert handle.get_slice("a.weight").get_shape() == [3, 4]
    loaded = load_file(str(path))
    assert loaded["b"].dtype == torch.bfloat16


def test_pyav_writes_probes_and_decodes_video(tmp_path: Path) -> None:
    from latentflow.engine.data_pipeline import probe_video
    from latentflow.engine.video import load_clip, write_video

    path = tmp_path / "clip.mp4"
    frames = [Image.new("RGB", (64, 48), (i * 30, 80, 200 - i * 20)) for i in range(6)]
    write_video(path, frames, fps=8)
    width, height, count, fps = probe_video(path)
    assert (width, height, count) == (64, 48, 6)
    assert fps == pytest.approx(8, rel=0.01)
    clip = load_clip(path, (32, 32), frames=3)
    assert len(clip) == 3 and clip[0].size == (32, 32)


def test_pyav_resamples_audio(tmp_path: Path) -> None:
    import av

    from latentflow.engine.audio import load_audio

    path = tmp_path / "tone.wav"
    rate = 16000
    with av.open(str(path), "w") as container:
        stream = container.add_stream("pcm_s16le", rate=rate, layout="mono")
        samples = (np.sin(np.linspace(0, 200 * np.pi, rate // 2)) * 16000).astype(np.int16)[None, :]
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    wave = load_audio(path, rate=8000)
    assert wave is not None and wave.shape[0] == 2
    assert wave.shape[1] == pytest.approx(4000, abs=64)
    assert float(wave.abs().max()) <= 1.0


def test_pillow_resampling_and_numpy_round_trip() -> None:
    from PIL import ImageOps

    picture = Image.fromarray(np.full((40, 60, 3), 127, dtype=np.uint8))
    fitted = ImageOps.fit(picture, (30, 30), method=Image.Resampling.LANCZOS)
    assert np.asarray(fitted).shape == (30, 30, 3)
    tensor = torch.from_numpy(np.asarray(fitted).copy()).permute(2, 0, 1).float() / 255
    assert tensor.shape == (3, 30, 30)


def test_pyarrow_parquet_round_trip(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"caption": ["a", "b"], "image": [b"\x00", b"\x01"]}), path)
    table = pq.read_table(path)
    assert table.num_rows == 2 and table.column("caption").to_pylist() == ["a", "b"]


def test_huggingface_hub_names_the_studio_imports() -> None:
    import huggingface_hub
    from huggingface_hub import constants
    from huggingface_hub.errors import RemoteEntryNotFoundError  # noqa: F401

    for name in ("hf_hub_download", "snapshot_download", "scan_cache_dir", "HfApi", "list_repo_files"):
        assert callable(getattr(huggingface_hub, name)), name
    assert isinstance(constants.HF_HUB_CACHE, str)
    api = huggingface_hub.HfApi()
    assert callable(api.list_repo_files)


def test_fastapi_serves_the_health_endpoint() -> None:
    from fastapi.testclient import TestClient

    from latentflow.main import app

    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    json.dumps(response.json())


def test_torch_basics_the_trainer_uses() -> None:
    layer = torch.nn.Linear(4, 2).to(torch.bfloat16)
    out = layer(torch.randn(3, 4, dtype=torch.bfloat16))
    out.float().sum().backward()
    assert layer.weight.grad is not None
    attention = torch.nn.functional.scaled_dot_product_attention(*(torch.randn(1, 2, 5, 8) for _ in range(3)))
    assert attention.shape == (1, 2, 5, 8)
    assert torch.distributions.Normal(0.0, 1.0).sample((4,)).shape == (4,)
