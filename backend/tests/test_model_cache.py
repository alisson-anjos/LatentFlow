from __future__ import annotations

from pathlib import Path

import pytest

from latentflow.engine import model_cache


def _fake_cache(root: Path) -> None:
    repo = root / "models--org--toy"
    (repo / "blobs").mkdir(parents=True)
    (repo / "refs").mkdir()
    snapshot = repo / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (repo / "blobs" / "b1").write_bytes(b"x" * 1000)
    (snapshot / "model.safetensors").symlink_to("../../blobs/b1")
    (repo / "refs" / "main").write_text("a" * 40)


def test_models_are_listed_and_removed(tmp_path: Path, monkeypatch) -> None:
    import huggingface_hub
    from huggingface_hub import constants

    _fake_cache(tmp_path)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    scan = huggingface_hub.scan_cache_dir
    monkeypatch.setattr(model_cache, "_scan", lambda: scan(str(tmp_path)))
    listed = model_cache.overview()
    assert [(m["id"], m["bytes"], m["files"]) for m in listed["models"]] == [("org/toy", 1000, ["model.safetensors"])]
    with pytest.raises(KeyError):
        model_cache.remove("org/other")
    assert model_cache.remove("org/toy") == 1000
    assert not (tmp_path / "models--org--toy").exists()
