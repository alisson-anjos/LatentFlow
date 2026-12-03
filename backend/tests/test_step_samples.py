from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from latentflow.core.database import db_create_run, db_get_run_detail, db_insert_metric, init_db
from latentflow.training.step_samples import step_samples
from latentflow.training.telemetry import SampleInfo


def _info(path: Path) -> SampleInfo:
    return SampleInfo(name=path.name, path=str(path), caption="a caption", thumbnail="", latent_shape="", text_shape="")


def _clip(path: Path) -> Path:
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=8)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for i in range(4):
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), i * 40, dtype=np.uint8), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def test_every_file_of_a_step_is_listed_once_with_its_kind(tmp_path: Path) -> None:
    infos = [_info(tmp_path / "a.png"), _info(tmp_path / "b.mp4"), _info(tmp_path / "c.wav")]
    used = step_samples(infos, [1, 0, 1, 2])
    assert [(u["name"], u["kind"]) for u in used] == [("b.mp4", "video"), ("a.png", "image"), ("c.wav", "audio")]


def test_step_samples_survive_in_the_run_history(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LATENTFLOW_DB_PATH", str(tmp_path / "t.db"))
    init_db()
    db_create_run("r1", "t", "w")
    used = step_samples([_info(tmp_path / "a.png")], [0])
    db_insert_metric("r1", step=1, loss=0.5, sample_name="a.png", sample_path=used[0]["path"], step_samples=used)
    metric = db_get_run_detail("r1")["metrics"][0]
    assert metric["step_samples"] == used and metric["sample_name"] == "a.png"


def test_preview_routes_serve_images_videos_and_refuse_other_files(tmp_path: Path, monkeypatch) -> None:
    from latentflow.main import app

    monkeypatch.setenv("LATENTFLOW_AUTH_ENABLED", "false")
    Image.new("RGB", (900, 600), (255, 0, 0)).save(tmp_path / "a.png")
    clip = _clip(tmp_path / "b.mp4")
    (tmp_path / "secret.pem").write_text("no")
    client = TestClient(app)
    for path in (tmp_path / "a.png", clip):
        response = client.get("/api/dataset/image", params={"path": str(path), "max_size": 96})
        assert response.status_code == 200 and response.headers["content-type"] == "image/webp"
    info = client.get("/api/dataset/artifact", params={"path": str(clip)}).json()
    assert info["kind"] == "video" and client.get(info["media_url"]).status_code == 200
    for route in ("image", "media", "artifact"):
        assert client.get(f"/api/dataset/{route}", params={"path": str(tmp_path / "secret.pem")}).status_code == 404


def test_a_large_batch_keeps_every_file_with_captions_only_for_the_first(tmp_path: Path) -> None:
    infos = [_info(tmp_path / f"{i}.png") for i in range(250)]
    used = step_samples(infos, list(range(250)))
    assert len(used) == 250
    assert "caption" in used[15] and "caption" not in used[16]
