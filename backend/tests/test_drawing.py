from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from latentflow.engine.data_pipeline import Item
from latentflow.engine.detail_melt import blur
from latentflow.engine.drawing import Style, drawing
from latentflow.engine.video import write_video
from latentflow.streams.base import STREAMS, StreamContext


def _clip(frames: int = 6, h: int = 256, w: int = 384) -> torch.Tensor:
    """A textured disc on a plain wall, moving 3 px per frame."""
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    grain = torch.randn(h, w, generator=torch.Generator().manual_seed(0)) * 0.05
    out = []
    for t in range(frames):
        disc = ((x - 150 - 3 * t) ** 2 + (y - 128) ** 2 < 70**2).float()
        out.append(((0.25 + 0.5 * disc + torch.roll(grain, 3 * t, 1)).clamp(0, 1) * 255).byte()[..., None].expand(-1, -1, 3))
    return torch.stack(out)


def test_texture_goes_and_shapes_stay_in_place() -> None:
    clip = _clip()
    out = drawing(clip, Style(work=256, ink=0.0))
    a, b = (x.float().mean(-1)[:, None] / 255 for x in (clip, out))
    fine = lambda v: float((v - blur(v, 2.0))[..., 100:150, 130:170].std())  # noqa: E731 - inside the disc
    assert out.shape == clip.shape and fine(b) < 0.3 * fine(a)
    assert float(torch.corrcoef(torch.stack((blur(a, 3.0).flatten(), blur(b, 3.0).flatten())))[0, 1]) > 0.97


def test_lines_are_drawn_around_shapes_only() -> None:
    clip = _clip(2)
    with_ink, without = drawing(clip, Style(work=256, ink=1.0)), drawing(clip, Style(work=256, ink=0.0))
    darker = (without.float() - with_ink.float()).mean(-1)[0]
    assert float(darker.max()) > 15 and float(darker[:40, :40].mean()) < 2


def test_the_node_pairs_a_drawing_or_a_melted_copy(tmp_path: Path) -> None:
    source = tmp_path / "in" / "disc.mp4"
    source.parent.mkdir()
    write_video(source, [Image.fromarray(f.numpy()) for f in _clip(8)], 24, 8)
    node, guides = STREAMS["video_drawing"], []
    for share in (0.0, 1.0):
        p = {q.name: q.default for q in node.params} | {"width": 384, "height": 256, "frames": 5, "melted_share": share}
        for new in (1, 0):
            outputs, report = node.run({"media": [Item(path=source, caption="a disc")]}, p, StreamContext(tmp_path / "ws"))
            assert f"{new} new" in report
        (item,) = outputs["media"]
        assert item.guides[0].name == item.path.name and item.path.with_suffix(".txt").read_text() == "a disc"
        guides.append(item.guides[0].read_bytes())
    assert guides[0] != guides[1]


def test_a_folder_outside_the_datasets_is_refused(tmp_path: Path) -> None:
    node = STREAMS["video_drawing"]
    with pytest.raises(ValueError, match="Drawing Pairs"):
        node.run({"media": []}, {q.name: q.default for q in node.params} | {"folder": "../x"}, StreamContext(tmp_path))
