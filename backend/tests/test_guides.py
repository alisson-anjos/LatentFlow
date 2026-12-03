from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from latentflow.engine.data_pipeline import items_from_files
from latentflow.engine.guides import find_guides, guide_folders
from latentflow.models.flux2_native import sampling


def test_guides_are_paired_by_name_and_augmented_like_the_target(tmp_path: Path) -> None:
    for folder in ("targets", "refs"):
        (tmp_path / folder).mkdir()
        picture = Image.new("RGB", (32, 32), (255, 0, 0))
        picture.paste((0, 0, 255), (16, 0, 32, 32))
        picture.save(tmp_path / folder / "a.png")
    folders = guide_folders({"guide_mode": "same_name_folder", "guide_folder": str(tmp_path / "refs")}, Path)
    item = items_from_files([tmp_path / "targets" / "a.png"])[0]
    from dataclasses import replace

    item = replace(item, guides=find_guides(item.path, folders)).augmented({"hflip_prob": 1.0}, None)
    target, guide = item.render()[0], item.render_guides()[0]
    assert target.getpixel((2, 2)) == guide.getpixel((2, 2)) == (0, 0, 255)
    with pytest.raises(RuntimeError, match="no guide"):
        find_guides(tmp_path / "targets" / "missing.png", folders)
    with pytest.raises(RuntimeError, match="not implemented"):
        guide_folders({"guide_mode": "metadata_json_key"}, Path)


def test_reference_tokens_are_offset_in_time() -> None:
    tokens, ids = sampling.reference_tokens([torch.zeros(1, 4, 2, 2), torch.zeros(1, 4, 2, 3)])
    assert tokens.shape == (1, 10, 4)
    assert ids[0, :4, 0].unique().tolist() == [10.0] and ids[0, 4:, 0].unique().tolist() == [20.0]
