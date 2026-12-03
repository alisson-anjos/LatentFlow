"""What kind of media a file is, and a still picture that represents it."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from latentflow.engine.data_pipeline import IMAGE_EXTS, VIDEO_EXTS, _open_video

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}
TEXT_EXTS = {".txt", ".json", ".jsonl", ".md", ".csv"}


def media_kind(path: Path) -> str:
    """"image" | "video" | "audio" | "text" | "other"."""
    suffix = path.suffix.lower()
    for kind, extensions in (("image", IMAGE_EXTS), ("video", VIDEO_EXTS), ("audio", AUDIO_EXTS), ("text", TEXT_EXTS)):
        if suffix in extensions:
            return kind
    return "other"


def still_image(path: Path) -> Image.Image:
    """The image itself, or the first frame of a video."""
    if media_kind(path) == "video":
        with _open_video(path) as container:
            return next(container.decode(video=0)).to_image()
    with Image.open(path) as image:
        return image.convert("RGB")
