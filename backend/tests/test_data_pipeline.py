from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from latentflow.engine.data_pipeline import extract_frames, filter_items, items_from_files, plan_buckets


def _noise(path: Path, size: tuple[int, int], seed: int) -> Path:
    data = np.random.default_rng(seed).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(data).save(path)
    return path


def test_filter_drops_small_and_duplicate_images(tmp_path: Path) -> None:
    a = _noise(tmp_path / "a.png", (640, 640), 1)
    dup = _noise(tmp_path / "b.png", (640, 640), 1)
    small = _noise(tmp_path / "c.png", (200, 640), 2)
    Image.new("RGB", (640, 640), (255, 0, 0)).save(tmp_path / "red.png")
    Image.new("RGB", (640, 640), (0, 0, 255)).save(tmp_path / "blue.png")
    files = [a, dup, small, tmp_path / "red.png", tmp_path / "blue.png"]
    kept, report = filter_items(items_from_files(files), {"min_resolution": 512, "deduplicate": True})
    assert [i.path.name for i in kept] == ["a.png", "red.png", "blue.png"], report


def test_bucket_planner_respects_step_aspect_and_no_upscale(tmp_path: Path) -> None:
    wide = _noise(tmp_path / "wide.png", (1600, 800), 3)
    tiny = _noise(tmp_path / "tiny.png", (100, 100), 4)
    out, report = plan_buckets(items_from_files([wide, tiny]), {"target_resolutions": "512, 1024", "bucket_step": "64"})
    assert [i.path.name for i in out] == ["wide.png"], report
    width, height = out[0].bucket
    assert width % 64 == 0 and height % 64 == 0
    assert width <= 1600 and height <= 800 and width * height <= 1024 * 1024
    assert 1.6 < width / height <= 2.0


def test_video_frames_are_extracted_to_disk(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    clip = tmp_path / "clip.mp4"
    with av.open(str(clip), "w") as container:
        stream = container.add_stream("mpeg4", rate=8)
        stream.width, stream.height, stream.pix_fmt = 128, 96, "yuv420p"
        for i in range(24):
            data = np.random.default_rng(i // 8).integers(0, 255, (96, 128, 3), dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(data, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    (tmp_path / "clip.txt").write_text("noise clip")
    base = {"max_frames_per_video": 8, "drop_blurry_frames": False, "dedup_similar_frames": False}
    for mode, expected in (("every_n_frames", 3), ("first_middle_last", 3), ("fixed_fps", 3), ("sharpest_keyframes", 8)):
        params = {**base, "extraction_mode": mode, "frame_interval": 8, "extract_fps": 1.0}
        out, report = extract_frames(items_from_files([clip]), params, tmp_path / mode)
        assert len(out) == expected, (mode, report)
        assert all(i.path.exists() and i.caption == "noise clip" for i in out)
    planned, report = plan_buckets(
        items_from_files([clip]),
        {"enable_resolution_buckets": False, "enable_temporal_buckets": True, "frame_buckets": "1, 17, 33", "fps_buckets": "8"},
    )
    assert planned[0].frames == 17, report


def test_images_below_the_base_resolution_get_a_smaller_bucket(tmp_path: Path) -> None:
    small = _noise(tmp_path / "small.png", (400, 480), 5)
    out, report = plan_buckets(items_from_files([small]), {"target_resolutions": "512", "bucket_step": "32"})
    assert out and out[0].bucket[0] <= 400 and out[0].bucket[1] <= 480, report
