from __future__ import annotations

from pathlib import Path

import pytest

from latentflow.engine.dataset_stream import resolve_dataset_selection
from latentflow.engine.guides import find_guides, guide_folders


def _files(folder: Path, *names: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"x")


def _params(**extra) -> dict:
    return {"guide_mode": "multi_control_folders", "guide_folder": "", **extra}


def test_reference_folders_inside_the_dataset_are_found_in_number_order(tmp_path: Path) -> None:
    _files(tmp_path, "a.png", "b.png")
    for slot in ("control_10", "control_2", "control_1"):
        _files(tmp_path / slot, "a.png", "b.png")
    folders = guide_folders(_params(), Path, tmp_path)
    assert [f.name for f in folders] == ["control_1", "control_2", "control_10"]
    selection = resolve_dataset_selection("n", {"source_uri": str(tmp_path), "modality": "image",
                                                "exclude_folders": [str(f) for f in folders]})
    assert [f.name for f in selection.files] == ["a.png", "b.png"]
    assert [g.parent.name for g in find_guides(selection.files[0], folders)] == ["control_1", "control_2", "control_10"]


def test_one_listed_folder_with_subfolders_gives_every_slot(tmp_path: Path) -> None:
    for slot in ("1", "2", "3"):
        _files(tmp_path / "refs" / slot, "a.png")
    assert len(guide_folders(_params(guide_folder=str(tmp_path / "refs")), Path)) == 3


def test_missing_references_are_explained(tmp_path: Path) -> None:
    _files(tmp_path, "a.png")
    with pytest.raises(RuntimeError, match="control_1"):
        guide_folders(_params(), Path, tmp_path)


def test_optional_references_let_items_skip_later_reference_folders(tmp_path) -> None:
    import pytest

    from latentflow.engine.guides import find_guides

    target = tmp_path / "clip.mp4"
    target.write_bytes(b"x")
    folders = []
    for name in ("ref_1", "ref_2", "guide_1"):
        (tmp_path / name).mkdir()
        folders.append(tmp_path / name)
    (tmp_path / "ref_1" / "clip.png").write_bytes(b"x")
    (tmp_path / "guide_1" / "clip.mp4").write_bytes(b"x")
    with pytest.raises(RuntimeError):
        find_guides(target, folders)
    assert [p.parent.name for p in find_guides(target, folders, optional=True)] == ["ref_1", "guide_1"]
    (tmp_path / "guide_1" / "clip.mp4").unlink()
    with pytest.raises(RuntimeError):  # guides stay required
        find_guides(target, folders, optional=True)
