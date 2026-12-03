"""The pictures shown to the model for one file: the image, or evenly spaced video frames."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from latentflow.engine.data_pipeline import _open_video, probe_video
from latentflow.engine.media import media_kind


def pictures_of(path: Path, video_frames: int) -> list[Image.Image]:
    if media_kind(path) == "image":
        with Image.open(path) as image:
            return [image.convert("RGB")]
    if media_kind(path) != "video":
        raise RuntimeError(f"{path.name} is neither an image nor a video.")
    count = probe_video(path)[2]
    wanted = {round(i * (count - 1) / max(1, video_frames - 1)) for i in range(max(1, video_frames))}
    with _open_video(path) as container:
        found = [frame.to_image().convert("RGB") for index, frame in enumerate(container.decode(video=0)) if index in wanted]
    if not found:
        raise RuntimeError(f"No frames could be decoded from {path.name}.")
    return found
