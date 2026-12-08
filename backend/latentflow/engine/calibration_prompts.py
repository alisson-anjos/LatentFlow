"""Reading the prompts a text encoder calibration is fitted on.

A configured source that cannot be read is an error; the few built-in sentences are used only when no source
is given at all.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from latentflow.core.hf_auth import hf_token
from latentflow.models.common.downloads import fetch_file

COLUMNS = ("prompt", "text", "caption", "instruction", "content", "label", "expression", "query")
PROMPT_EXTENSIONS = {".txt", ".json", ".jsonl", ".parquet"}
_ROOT = Path(__file__).resolve().parents[3]


def has_local_prompt_source(path: Path) -> bool:
    if path.is_file():
        return path.suffix.lower() in PROMPT_EXTENSIONS
    return path.is_dir() and any(file.is_file() for file in path.rglob("*.txt"))


def spread(values: list[str], count: int) -> list[str]:
    """``count`` values taken evenly across the whole list, so a dataset sorted by language is covered."""
    if len(values) <= count:
        return values
    return [values[i * len(values) // count] for i in range(count)]


def _first_text(record: Any) -> str:
    if isinstance(record, str):
        return record.strip()
    for column in COLUMNS:
        if isinstance(record, dict) and str(record.get(column) or "").strip():
            return str(record[column]).strip()
    return ""


def _from_lines(lines: Iterable[str]) -> list[str]:
    return [_first_text(json.loads(line)) for line in lines if line.strip()]


def _unique_prompts(values: Iterable[str]) -> list[str]:
    cleaned = (value.strip() for value in values)
    return list(dict.fromkeys(value for value in cleaned if value))


def from_file(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        column = next((c for c in COLUMNS if c in table.column_names), None)
        return [str(v).strip() for v in table.column(column).to_pylist() if v] if column else []
    text = path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".jsonl":
        return _from_lines(text.splitlines())
    if suffix == ".json":
        data = json.loads(text)
        return [_first_text(i) for i in (data.get("prompts", []) if isinstance(data, dict) else data)]
    return text.splitlines()


def from_hub(repo: str, split: str) -> list[str]:
    """Prompts of the first data file (parquet, JSONL, JSON or text) that has a recognised text column."""
    from huggingface_hub import list_repo_files

    files = [f for f in list_repo_files(repo, repo_type="dataset", token=hf_token())
             if f.lower().endswith((".parquet", ".jsonl", ".json", ".txt")) and not f.lower().endswith("readme.txt")]
    # data folders and files named after the split or after text come first
    files.sort(key=lambda f: (not f.startswith("data/"), split not in f and "text" not in f, not f.endswith(".parquet"), f))
    for name in files[:20]:
        from huggingface_hub import hf_hub_download

        found = _unique_prompts(from_file(Path(hf_hub_download(repo, name, repo_type="dataset", token=hf_token()))))
        if len(found) >= 2:
            return found
    return []


def load_calibration_prompts(ds_params: dict[str, Any], max_prompts: int, fallback: list[str]) -> tuple[list[str], str]:
    source = str(ds_params.get("source_uri", "")).strip()
    if not source:
        return fallback[: max(4, min(max_prompts, len(fallback)))], "builtin_fallback"
    if str(ds_params.get("source_type")) == "huggingface":
        found, origin = from_hub(source, str(ds_params.get("hf_split", "train") or "train")), f"hf:{source}"
    else:
        path = Path(source).expanduser()
        if not path.is_absolute():
            path = _ROOT / path
        if path.is_file():
            found = from_file(path)
        elif path.is_dir():
            found = [p.read_text(encoding="utf-8", errors="ignore") for p in sorted(path.rglob("*.txt"))]
        else:
            raise RuntimeError(f"Calibration prompts not found: {path}")
        origin = str(path)
    found = _unique_prompts(found)
    if len(found) < 2:
        raise RuntimeError(f"Calibration requires at least two distinct prompts in '{source}'.")
    return spread(found, max_prompts), origin
