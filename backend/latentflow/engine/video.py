"""Loading training clips."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

from PIL import Image, ImageOps

from latentflow.engine.data_pipeline import _open_video, probe_video


def load_clip(path: Path, size: tuple[int, int], frames: int, fps: float | None = None, start: float = 0.0,
              transform: Callable[[Image.Image], Image.Image] | None = None) -> list[Image.Image]:
    """``frames`` frames sampled at ``fps`` (source rate if None) from ``start`` seconds, transformed and fitted to ``size``."""
    return list(iter_frames(path, size, frames, fps, start, transform))


def iter_frames(path, size, frames, fps, start, transform):
    """Stream in presentation order, including repeated frames when upsampling."""
    _, _, count, source_fps = probe_video(path)
    rate = fps or source_fps
    if rate <= 0 or frames < 1 or start < 0 or start >= count / source_fps:
        raise ValueError(f"Invalid frame window for {path.name}")
    output = 0
    with _open_video(path) as container:
        for index, frame in enumerate(container.decode(video=0)):
            picture = None
            while index >= min(count - 1, int((start + output / rate) * source_fps + 1e-6)):
                if picture is None:
                    picture = frame.to_image()
                result = transform(picture.copy()) if transform else picture
                yield ImageOps.fit(result, size, method=Image.Resampling.LANCZOS) if size else result
                output += 1
                if output == frames:
                    return
    raise RuntimeError(f"Incomplete clip {path.name}: decoded {output}/{frames} frames")


def frame_at(path: Path, seconds: float) -> Image.Image:
    """The frame shown at ``seconds``, read from the key frame before it; the last frame when the clip is shorter."""
    from latentflow.engine.data_pipeline import _open_video
    with _open_video(path) as container:
        stream = container.streams.video[0]
        if seconds > 0:
            container.seek(int(seconds * 1_000_000))
        first = float((stream.start_time or 0) * stream.time_base)
        half = 0.5 / float(stream.average_rate or 24)
        frame = None
        for frame in container.decode(stream):
            if frame.time is None or frame.time - first >= seconds - half:
                break
        if frame is None:
            raise RuntimeError(f"No decodable frame in {Path(path).name}")
        return frame.to_image()


def iter_item(item):
    from latentflow.engine.data_pipeline import video_window
    frames, fps = video_window(item)
    return iter_frames(item.path, item.bucket, frames, fps, item.start, item.video_transform())


def sample_frames(item, samples):
    from latentflow.engine.data_pipeline import video_window
    frames, fps = video_window(item)
    return iter_frames(item.path, item.bucket, samples, fps * samples / max(frames, 1),
                       item.start, item.video_transform())


def export_video(item, target):
    """Encode incrementally and mux the matching audio interval before publishing."""
    import subprocess
    import tempfile
    from latentflow.engine.data_pipeline import video_window
    count, fps = video_window(item)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        silent = Path(tmp) / "silent.mp4"
        write_video(silent, iter_item(item), fps)
        with _open_video(item.audio_path or item.path) as source:
            audio = bool(source.streams.audio)
        if item.muted or not audio:
            silent.replace(target)
            return
        result = Path(tmp) / "result.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(silent), "-ss", str(item.start),
                        "-t", str(count / fps), "-i", str(item.audio_path or item.path), "-map", "0:v", "-map", "1:a:0",
                        "-c:v", "copy", "-c:a", "aac", str(result)], check=True)
        result.replace(target)


def write_video(path: Path, frames: Iterable[Image.Image], fps: float, crf: int | None = None) -> None:
    """Frames of one size to an MP4 file. ``crf``: x264 quality, lower is better (None: the encoder's default)."""
    from fractions import Fraction
    from itertools import chain
    import av

    iterator = iter(frames)
    first = next(iterator)

    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=Fraction(fps).limit_denominator(60000))
        if crf is not None:
            stream.options = {"crf": str(crf)}
        stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = (
            first.width, first.height, "yuv444p" if first.width % 2 or first.height % 2 else "yuv420p"
        )
        for picture in chain([first], iterator):
            for packet in stream.encode(av.VideoFrame.from_image(picture)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
