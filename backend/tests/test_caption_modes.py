from pathlib import Path

from latentflow.engine.data_pipeline import items_from_files
from latentflow.execution.nodes.data_sources import _captioned


def _items(tmp_path: Path):
    folder = tmp_path / "head_swap"
    folder.mkdir()
    (folder / "a.png").write_bytes(b"x")
    (folder / "b.png").write_bytes(b"x")
    (folder / "a.txt").write_text("own caption")
    return items_from_files([folder / "a.png", folder / "b.png"]), folder


def test_fixed_caption_replaces_every_caption(tmp_path) -> None:
    items, folder = _items(tmp_path)
    out = _captioned(items, {"caption_mode": "fixed_text", "default_caption": "swap the head"}, folder)
    assert [i.caption for i in out] == ["swap the head", "swap the head"]


def test_default_caption_fills_only_missing_ones(tmp_path) -> None:
    items, folder = _items(tmp_path)
    out = _captioned(items, {"caption_mode": "same_name_txt", "default_caption": "swap the head"}, folder)
    assert [i.caption for i in out] == ["own caption", "swap the head"]


def test_folder_name_is_the_caption(tmp_path) -> None:
    items, folder = _items(tmp_path)
    assert {i.caption for i in _captioned(items, {"caption_mode": "folder_trigger"}, folder)} == {"head swap"}
