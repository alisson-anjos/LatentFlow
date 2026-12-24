import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from latentflow.engine.data_pipeline import Item
from latentflow.engine.detail_melt import MATCH, SIZES, _grid, blur, melt, motion_back, shifts, split, streaks
from latentflow.engine.video import load_clip, write_video
from latentflow.streams.base import STREAMS, StreamContext


def _clip(frames: int = 8, h: int = 256, w: int = 384, step: int = 4) -> torch.Tensor:
    """A textured picture that slides ``step`` px per frame."""
    noise = torch.randn(1, 3, h, w + frames * step, generator=torch.Generator().manual_seed(3))
    picture = sum(blur(noise, s) * s for s in (1.0, 2.0, 4.0, 8.0))
    picture = ((picture / picture.std() * 0.18 + 0.5).clamp(0, 1) * 255).byte()[0].permute(1, 2, 0)
    return torch.stack([picture[:, t * step : t * step + w] for t in range(frames)])


def test_the_parts_add_up_to_the_picture() -> None:
    x = torch.rand(1, 3, 96, 128)
    assert torch.allclose(sum(split(x)), x, atol=1e-6)


def test_the_motion_of_a_sliding_picture_is_found() -> None:
    gray = _clip().float().mean(-1)[:, None] / 255
    flow = motion_back(gray)[:, :, 60:-60, 60:-60]
    assert flow[:, 0].median() == pytest.approx(4, abs=0.3) and flow[:, 1].median() == pytest.approx(0, abs=0.3)


def test_shifts_give_the_measured_correlation() -> None:
    gray = _clip(1)[0].float().mean(-1)[None, None] / 255
    found = shifts(gray)
    assert found.shape == (len(MATCH), len(SIZES)) and bool((found > 0).all()) and bool((found < 25).all())
    generator, fine = torch.Generator().manual_seed(0), split(gray)[2][0, 0]
    seen = [torch.corrcoef(torch.stack((fine.flatten(), torch.roll(fine, tuple(d.tolist()), (0, 1)).flatten())))[0, 1]
            for d in (torch.randn(300, 2, generator=generator) * found[2, 2]).round().int()]
    assert float(torch.stack(seen).mean()) == pytest.approx(MATCH[2][2], abs=0.1)


def test_detail_moves_but_is_not_blurred() -> None:
    clip = _clip()
    out = melt(clip, 1.0, seed=1)
    a, b = (x.float().permute(0, 3, 1, 2) / 255 for x in (clip, out))
    energy, match = [], []
    for u, v in zip(split(a), split(b)):
        u, v = u - u.mean(), v - v.mean()
        energy.append(float((v.pow(2).mean() / u.pow(2).mean()).sqrt()))
        match.append(float((u * v).mean() / (u.pow(2).mean() * v.pow(2).mean()).sqrt()))
    assert all(0.7 < e < 1.2 for e in energy)
    assert match[0] < 0.6 and match == sorted(match) and match[-1] > 0.8  # small detail loses its place, the body does not
    assert torch.equal(out, melt(clip, 1.0, seed=1)) and not torch.equal(out, melt(clip, 1.0, seed=2))
    assert torch.equal(melt(clip, 0.0), clip)


def test_crumbling_tears_patches_and_not_the_whole_picture() -> None:
    clip = _clip()
    smooth, torn = melt(clip, 1.0, seed=1), melt(clip, 1.0, seed=1, crumble=1.0)
    change = blur((torn.float() - smooth.float()).abs().mean(-1)[-1][None, None], 8.0)
    assert float(change.max()) > 4 * float(change.min()) and float(change.mean()) > 1
    assert not torch.equal(melt(clip, 0.0, crumble=1.0), clip)


def test_streaks_follow_the_motion() -> None:
    noise = torch.randn(1, 1, 96, 128, generator=torch.Generator().manual_seed(0))
    way = torch.zeros(1, 2, 96, 128)
    way[:, 0] = 1  # everything moves sideways
    lines = streaks(noise, way, _grid(96, 128, torch.device("cpu")))[0, 0]
    along, across = lines.diff(dim=1).abs().mean(), lines.diff(dim=0).abs().mean()
    assert float(across) > 3 * float(along) and abs(float(lines.std()) - 1) < 1e-3


def _run(tmp_path: Path, **changes):
    source = tmp_path / "in" / "walk.mp4"
    source.parent.mkdir(exist_ok=True)
    if not source.exists():
        write_video(source, [Image.fromarray(f.numpy()) for f in _clip(12)], 24, 8)
    node = STREAMS["video_melt_detail"]
    settings = {p.name: p.default for p in node.params} | {"width": 384, "height": 256, "frames": 5} | changes
    seen: list = []
    outputs, report = node.run({"media": [Item(path=source, caption="a walk")]}, settings,
                               StreamContext(tmp_path / "ws", lambda done, total: seen.append((done, total))))
    return outputs["media"], report, seen


def test_the_node_writes_pairs_and_reuses_them(tmp_path: Path) -> None:
    (item,), report, seen = _run(tmp_path, crop_width=128, crop_height=96)
    (guide,) = item.guides
    assert guide.parent.name == "guide" and guide.name == item.path.name  # guide latents, paired by name
    assert (item.bucket, item.frames, item.fps, item.start) == ((128, 96), 5, 24.0, 0.0)
    assert item.path.with_suffix(".txt").read_text() == "a walk" and "1 new" in report and seen == [(1, 1)]
    sharp, melted = (np.stack([np.asarray(f, dtype=float) for f in load_clip(p, (128, 96), 5)]) for p in (item.path, guide))
    assert sharp.shape == melted.shape and np.abs(sharp - melted).mean() > 1
    again, report, _ = _run(tmp_path, crop_width=128, crop_height=96)
    assert again[0].path == item.path and "0 new" in report
    other, _, _ = _run(tmp_path, crop_width=128, crop_height=96, seed=7)
    assert other[0].path != item.path


def test_the_node_refuses_what_cannot_work(tmp_path: Path) -> None:
    for changes in ({"folder": "../out"}, {"folder": " "}, {"crop_width": 64}, {"strength_min": 2.0}, {"crop_width": 512, "crop_height": 512}):
        with pytest.raises(ValueError):
            _run(tmp_path, **changes)
    with pytest.raises(RuntimeError, match="no clip has"):
        _run(tmp_path, frames=100)
