"""Loading training clips."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

from latentflow.engine.data_pipeline import _open_video, probe_video


def load_clip(path: Path, size: tuple[int, int], frames: int, fps: float | None = None, start: float = 0.0,
              transform: Callable[[Image.Image], Image.Image] | None = None) -> list[Image.Image]:
    """``frames`` frames sampled at ``fps`` (source rate if None) from ``start`` seconds, transformed and fitted to ``size``."""
    _, _, count, source_fps = probe_video(path)
    step = max(1.0, source_fps / fps) if fps else 1.0
    first = int(round(start * source_fps))
    wanted = [min(count - 1, first + int(round(i * step))) for i in range(frames)]
    with _open_video(path) as container:
        decoded = {}
        for index, frame in enumerate(container.decode(video=0)):
            if index in wanted:
                picture = frame.to_image()
                if transform is not None:
                    picture = transform(picture)
                decoded[index] = ImageOps.fit(picture, size, method=Image.Resampling.LANCZOS)
            if index >= wanted[-1]:
                break
    if not decoded:
        raise RuntimeError(f"No frames could be decoded from {path.name}.")
    fallback = decoded[max(decoded)]
    return [decoded.get(i, fallback) for i in wanted]


def write_video(path: Path, frames: list[Image.Image], fps: int) -> None:
    """Frames of one size to an MP4 file."""
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = frames[0].width, frames[0].height, "yuv420p"
        for picture in frames:
            for packet in stream.encode(av.VideoFrame.from_image(picture)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
