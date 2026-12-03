from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from latentflow.engine.dataset_sources import extract_zip, fetch_hf_dataset, parse_repo_id, read_captions, wanted_count


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (1, 2, 3)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_zip_extraction_blocks_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "d.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("a.png", _png())
        zf.writestr("../escape.txt", "no")
    folder = extract_zip(archive, tmp_path / "out")
    assert (folder / "a.png").exists() and not (tmp_path / "out" / "escape.txt").exists()


def test_repo_ids_counts_and_metadata(tmp_path: Path) -> None:
    assert parse_repo_id("hf://org/name") == "org/name"
    with pytest.raises(RuntimeError):
        parse_repo_id("not a repo")
    assert wanted_count({"iteration_mode": "range_slice", "start_index": 5, "item_limit": 3}) == 8
    assert wanted_count({"iteration_mode": "all_once"}) is None
    (tmp_path / "metadata.jsonl").write_text(json.dumps({"file_name": "a.png", "caption": "hi"}) + "\n")
    assert read_captions(tmp_path, {}) == {"a.png": "hi"}


def test_parquet_dataset_is_materialised(tmp_path: Path, monkeypatch) -> None:
    pa = pytest.importorskip("pyarrow")
    import huggingface_hub
    import pyarrow.parquet as pq

    shard = tmp_path / "train-00000.parquet"
    pq.write_table(pa.table({"image": [{"bytes": _png(), "path": "x.png"}] * 3, "text": ["one", "two", "three"]}), shard)
    info = SimpleNamespace(siblings=[SimpleNamespace(rfilename="data/train-00000.parquet", size=shard.stat().st_size)])
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda self, *a, **k: info)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(shard))
    folder = fetch_hf_dataset("org/name", {"iteration_mode": "first_n", "item_limit": 2}, tmp_path / "hf", lambda _: None)
    assert sorted(p.name for p in folder.glob("0*")) == ["000000.png", "000000.txt", "000001.png", "000001.txt"]
    assert (folder / "000001.txt").read_text().strip() == "two"


def test_zip_in_workspace_relative_path_passes_validation_from_backend_cwd() -> None:
    import asyncio
    import uuid
    from latentflow.core.node_validator import validate_node_config

    root = Path(__file__).resolve().parents[2] / "workspace" / "datasets"
    root.mkdir(parents=True, exist_ok=True)
    archive = root / f"qa_{uuid.uuid4().hex[:8]}.zip"
    try:
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("a.png", _png())
        params = {"source_type": "zip_archive", "source_uri": f"./workspace/datasets/{archive.name}"}
        assert asyncio.run(validate_node_config("dataset_loader", params))["status"] == "valid"
    finally:
        archive.unlink(missing_ok=True)
