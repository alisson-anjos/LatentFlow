from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from latentflow.engine.data_pipeline import Item
from latentflow.training.backends import minimax_h3_video as module


def _backend(mode: str = "ref2va"):
    backend = next(c for c in vars(module).values() if isinstance(c, type) and "encode_item" in vars(c)).__new__(
        next(c for c in vars(module).values() if isinstance(c, type) and "encode_item" in vars(c)))
    backend.params, backend.mode, backend.local_mode, backend.patch_plan, backend.name = {}, mode, False, None, "H3"
    backend.encode_image = lambda image: torch.full((1, 24, 1, image.height // 16, image.width // 16), float(np.asarray(image).mean()))
    backend._sound = lambda wave, steps=None: torch.zeros(1, 32, steps)
    backend._prompt = lambda segments: {"embeds": torch.zeros(1, 4), "tags": torch.zeros(1)}
    return backend


def _pair(root: Path) -> Item:
    (root / "guide").mkdir()
    for folder, tone in ((root, 200), (root / "guide", 40)):
        Image.new("RGB", (128, 96), (tone,) * 3).save(folder / "skin.png")
    return Item(path=root / "skin.png", guides=(root / "guide" / "skin.png",), bucket=(128, 96), caption="x")


def test_a_photo_is_a_video_of_one_frame_with_its_guide(tmp_path: Path) -> None:
    latent, conditioning, references, picture = _backend().encode_item(_pair(tmp_path), "x")
    assert latent.shape == (1, 24, 1, 6, 8) and picture.size == (128, 96)
    assert float(latent.mean()) == 200 and float(references[0]["video"].mean()) == 40
    assert references[0]["guide"].steps == 1 and conditioning["audio"].shape[-1] >= 1 and not conditioning["audio_supervised"]


def test_a_photo_is_refused_where_it_cannot_work(tmp_path: Path) -> None:
    item = _pair(tmp_path)
    with pytest.raises(RuntimeError, match="video clips only"):
        _backend("fl2va").encode_item(item, "x")
    with pytest.raises(RuntimeError, match="guide"):
        item.guides[0].rename(tmp_path / "other.png")
        _backend().encode_item(Item(path=item.path, guides=(tmp_path / "other.png",), bucket=(128, 96)), "x")
