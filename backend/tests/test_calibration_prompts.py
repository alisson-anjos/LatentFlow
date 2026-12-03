from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from latentflow.engine.calibration_prompts import load_calibration_prompts, spread

FALLBACK = ["a", "b", "c", "d", "e"]


def test_parquet_and_jsonl_prompts_are_read(tmp_path: Path) -> None:
    pq.write_table(pa.table({"id": [1, 2, 3], "prompt": ["one", "two", "three"]}), tmp_path / "p.parquet")
    (tmp_path / "p.jsonl").write_text('{"text": "x"}\n{"caption": "y"}\n')
    assert load_calibration_prompts({"source_uri": str(tmp_path / "p.parquet")}, 10, FALLBACK)[0] == ["one", "two", "three"]
    assert load_calibration_prompts({"source_uri": str(tmp_path / "p.jsonl")}, 10, FALLBACK)[0] == ["x", "y"]


def test_a_configured_source_never_falls_back_silently(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="not found"):
        load_calibration_prompts({"source_uri": str(tmp_path / "missing")}, 10, FALLBACK)
    assert load_calibration_prompts({"source_uri": ""}, 10, FALLBACK)[1] == "builtin_fallback"


def test_samples_cover_the_whole_list() -> None:
    assert spread([str(i) for i in range(100)], 4) == ["0", "25", "50", "75"]


def test_repeated_captions_cannot_count_as_distinct_calibration_prompts(tmp_path: Path) -> None:
    prompt_file = tmp_path / "captions.txt"
    prompt_file.write_text("same caption\n same caption \n\n")
    with pytest.raises(RuntimeError, match="two distinct prompts"):
        load_calibration_prompts({"source_uri": str(prompt_file)}, 10, FALLBACK)
    prompt_file.write_text("first\n first \nsecond\nfirst\n")
    assert load_calibration_prompts({"source_uri": str(prompt_file)}, 2, FALLBACK)[0] == ["first", "second"]
