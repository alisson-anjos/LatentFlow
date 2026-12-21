from dataclasses import replace
import subprocess

from PIL import Image
import pytest

from latentflow.engine.data_pipeline import Item, plan_buckets, probe_video, filter_items
from latentflow.engine.dataset_forge import export_forged_item
from latentflow.engine.video import iter_item, write_video
from latentflow.engine.audio import load_audio
from latentflow.transforms.base import AppliedOp


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "source.mp4"
    raw = tmp_path / "raw.mp4"
    write_video(raw, [Image.new("RGB", (64, 32), c) for c in ("black", "white") for _ in range(10)], 10)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(raw), "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=2", "-c:v", "copy", str(path)], check=True)
    return Item(path)


def test_sampling(clip):
    params = dict(enable_resolution_buckets=False, enable_temporal_buckets=True,
                  fps_buckets="10", frame_buckets="5")
    trimmed = replace(clip, start=0.5, frames=10, fps=10)
    def plan(mode):
        return plan_buckets([trimmed], dict(params, temporal_crop_mode=mode))[0][0]
    assert plan("head_crop").start == .5
    assert .5 <= plan("random_window").start <= 1
    assert plan("uniform_stride").fps == 5
    assert len(list(iter_item(replace(clip, fps=20)))) == 40
    assert len(filter_items([replace(clip, frames=10), replace(clip, start=1)], {"min_resolution": 1})[0]) == 2


def test_export(clip, tmp_path):
    item = replace(clip, start=1, frames=5, fps=10, bucket=(32, 32),
                   ops=(AppliedOp.of("image_add_noise", {}, False),))
    pictures = list(iter_item(item))
    assert pictures[0].tobytes() != pictures[1].tobytes()
    assert pictures[0].tobytes() == next(iter_item(item)).tobytes()
    assert item.video_transform(True)(Image.new("RGB", (8, 8))).getbbox() is None
    export_forged_item(item, {"output_dir": str(tmp_path / "out")})
    path = next((tmp_path / "out").glob("*.mp4"))
    assert probe_video(path) == (32, 32, 5, 10)
    assert load_audio(path, 16000).shape[-1] == pytest.approx(8000, abs=450)
    assert next(iter_item(Item(path))).getpixel((0, 0))[0] > 170


def test_video_nodes(clip, tmp_path, monkeypatch):
    from latentflow.streams.base import StreamContext, STREAMS
    from latentflow.transforms import faces

    def run(name, items, **params):
        op = STREAMS["video_"+name]
        return op.run({"media":items}, {**{p.name:p.default for p in op.params}, **params}, StreamContext(tmp_path))[0]["media"]

    scenes = run("scene_split", [clip])
    assert [(s.start,s.frames) for s in scenes] == [(0,10),(1,10)]
    assert run("motion_filter", [clip,clip,*scenes]) == [clip]
    windows = run("temporal_augment", scenes, seconds=.5)
    assert len(windows)==4 and windows == run("temporal_augment", scenes, seconds=.5)
    assert run("audio_ops", scenes, strip=True)[0].muted
    assert run("audio_ops", scenes, normalize=True)[0].audio_path.is_file()
    assert len(run("ref_builder", scenes, voice=True, anchors=True)[0].guides)==4
    monkeypatch.setattr(faces,"find_face",lambda image, threshold:(10,10,20,20))
    tracked = run("subject_track_crop", scenes, width=16, height=32)
    assert next(iter_item(tracked[0])).size == (16,32)
