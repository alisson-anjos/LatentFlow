from __future__ import annotations

import asyncio
import json
from pathlib import Path

from latentflow.core.node_validator import validate_node_config
from latentflow.core.setup_check import MESSAGES, setup_issues
from latentflow.core.types import GraphNode


def _node(kind: str, **params) -> GraphNode:
    return GraphNode(id="n", type=kind, params=params)


def test_an_unconfigured_workflow_says_what_to_do(tmp_path: Path) -> None:
    missing = setup_issues([_node("dataset_loader", source_type="local_folder", source_uri=str(tmp_path / "nothing"))])
    assert missing[0].code == "dataset_folder_missing" and "Dataset Path" in missing[0].message and missing[0].node_id == "n"
    assert setup_issues([_node("dataset_loader", source_type="local_folder", source_uri=str(tmp_path))])[0].code == "dataset_folder_empty"
    (tmp_path / "a.png").write_bytes(b"x")
    assert not setup_issues([_node("dataset_loader", source_type="local_folder", source_uri=str(tmp_path))])
    codes = [i.code for i in setup_issues([_node("model_file", path=""), _node("load_image", image_path=str(tmp_path / "b.png")),
                                           _node("dit_model", model_source="local_safetensors_or_folder", local_model_path="/no/model.safetensors"),
                                           _node("dit_model", model_source="huggingface_auto")])]
    assert codes == ["model_unset", "media_missing", "model_missing"]


def test_platos_key_accepts_local_prompt_files_and_folders(tmp_path: Path) -> None:
    prompt_file = tmp_path / "prompts.txt"
    prompt_file.write_text("A red fox\nA blue bird\n", encoding="utf-8")
    for path in (prompt_file, tmp_path):
        loader = _node("dataset_loader", source_type="local_folder", source_uri=str(path), modality="text")
        assert not setup_issues([loader, _node("platos_key")])
        if path.is_file():
            assert setup_issues([loader])[0].code == "dataset_folder_missing"
        else:
            assert not setup_issues([loader])  # Local text streams accept directories.
        assert asyncio.run(validate_node_config("dataset_loader", loader.params))["valid"]


def test_every_message_is_translated_in_every_language() -> None:
    locales = Path(__file__).resolve().parents[2] / "frontend" / "src" / "i18n" / "locales"
    for name in ("en", "pt", "es", "ru", "zh"):
        table = json.loads((locales / f"{name}.json").read_text(encoding="utf-8"))
        for code, english in MESSAGES.items():
            text = table[f"issue.{code}"]
            assert {p for p in ("{path}", "{node}") if p in english} == {p for p in ("{path}", "{node}") if p in text}, (name, code)


def test_model_file_accepts_a_file_a_folder_of_shards_or_a_repository_id(tmp_path: Path) -> None:
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"x")
    for path in (str(tmp_path / "model-00001-of-00002.safetensors"), str(tmp_path), "Qwen/Qwen4-35B-A3B"):
        assert not setup_issues([_node("model_file", path=path)]), path
    assert setup_issues([_node("model_file", path=str(tmp_path / "missing" / "model.safetensors"))])[0].code == "model_missing"


def test_explicit_warm_start_must_exist_unless_bypassed(tmp_path):
    path = tmp_path / "model.safetensors"
    node = _node("arch_compile", warm_start_path=str(path))
    issue, = setup_issues([node])
    assert (issue.node_id, issue.code) == ("n", "warm_start_missing")
    assert not setup_issues([node.model_copy(update={"bypassed": True})])
    assert not setup_issues([_node("arch_compile", warm_start_path="")])
    path.write_bytes(b"test")
    assert not setup_issues([node])
