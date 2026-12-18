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
        stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = 128, 96, "yuv420p"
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
    every, report = plan_buckets(  # 24 frames at 8 fps: 1 and 17 fit, 33 does not
        items_from_files([clip]),
        {"enable_resolution_buckets": False, "enable_temporal_buckets": True, "frame_buckets": "1, 17, 33",
         "fps_buckets": "8", "multi_length": True},
    )
    assert sorted(i.frames for i in every) == [1, 17] and all(i.fps == 8.0 for i in every), report
    both, _ = plan_buckets(
        items_from_files([clip]),
        {"target_resolutions": "64, 96", "bucket_step": "16", "min_bucket_reso": 32, "enable_temporal_buckets": True,
         "frame_buckets": "1, 17, 33", "fps_buckets": "8", "multi_length": True, "multi_scale": True},
    )
    assert len(both) == 4 and len({(i.bucket, i.frames) for i in both}) == 4  # 2 areas x 2 lengths


def test_images_below_the_base_resolution_get_a_smaller_bucket(tmp_path: Path) -> None:
    small = _noise(tmp_path / "small.png", (400, 480), 5)
    out, report = plan_buckets(items_from_files([small]), {"target_resolutions": "512", "bucket_step": "32"})
    assert out and out[0].bucket[0] <= 400 and out[0].bucket[1] <= 480, report


def test_every_resolution_gives_one_sample_per_area(tmp_path: Path) -> None:
    big = _noise(tmp_path / "big.png", (1536, 1024), 5)
    mid = _noise(tmp_path / "mid.png", (800, 800), 6)
    params = {"target_resolutions": "512x512; 1024x1024; 768", "bucket_step": "32"}

    one, _ = plan_buckets(items_from_files([big, mid]), params)  # off: the largest area that fits, as before
    assert [(i.path.name, i.bucket[0] * i.bucket[1] <= 1024 * 1024) for i in one] == [("big.png", True), ("mid.png", True)]
    assert one == plan_buckets(items_from_files([big, mid]), {**params, "target_resolutions": "512, 1024, 768"})[0]

    every, report = plan_buckets(items_from_files([big, mid]), {**params, "multi_scale": True})
    names = [i.path.name for i in every]
    assert names.count("big.png") == 3 and names.count("mid.png") == 2, report  # 800x800 is below 1024's area
    areas = sorted(i.bucket[0] * i.bucket[1] for i in every if i.path.name == "big.png")
    assert areas[0] <= 512 * 512 < areas[1] <= 768 * 768 < areas[2] <= 1024 * 1024
    assert all(i.bucket[0] % 32 == 0 and i.bucket[1] % 32 == 0 for i in every)
    assert one[0].bucket in [i.bucket for i in every if i.path.name == "big.png"]

    # without Never Upscale every picture gets every area
    upscaled, _ = plan_buckets(items_from_files([mid]), {**params, "multi_scale": True, "no_upscale": False})
    assert len(upscaled) == 3


def test_target_areas_accept_sizes_and_reject_words(tmp_path: Path) -> None:
    from latentflow.engine.data_pipeline import _base_list

    assert _base_list("512x512;1024x1024;768", []) == [512, 768, 1024]
    assert _base_list("1344x768", []) == [1015]
    assert _base_list("", [512]) == [512]
    with pytest.raises(ValueError, match="not a size"):
        _base_list("big", [])
