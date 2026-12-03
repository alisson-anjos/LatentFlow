"""How MiniMax-H3 video presents a prompt with keyframes or ordered references to its text encoder."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from PIL import Image
from torch import Tensor

from latentflow.models.minimax_h3.text_encoder import VISION_MAX_PIXELS, H3TextEncoder
from latentflow.models.qwen3_vl.preprocess import prepare, prepare_frames

_VIDEO_AREA = (4096, 25_165_824)
_QWEN_FPS, _VIDEO_FPS = 2.0, 24


@dataclass
class Shown:
    """One reference as the text encoder sees it."""

    kind: str  # image | video | audio
    picture: Image.Image | None = None
    frames: list[Image.Image] = field(default_factory=list)  # at 24 fps
    has_audio: bool = False


def sampled_frames(frames: list[Image.Image]) -> tuple[list[Image.Image], list[float]]:
    """Frames at 2 per second, and the time of every pair."""
    ratio = _VIDEO_FPS / _QWEN_FPS
    chosen: list[int] = []
    cursor = 0.0
    while int(round(cursor)) < len(frames):
        index = int(round(cursor))
        if not chosen or index > chosen[-1]:
            chosen.append(index)
        cursor += ratio
    times = [i / _QWEN_FPS for i in range(len(chosen))]
    times += [times[-1]] * (len(times) % 2)
    return [frames[i] for i in chosen], [(a + b) / 2 for a, b in zip(times[::2], times[1::2])]


def keyframe_segments(prompt: str, keyframes: list[Image.Image]) -> list:
    segments: list = []
    for index, picture in enumerate(keyframes, start=1):
        segments += [f"<Picture {index}>: ", prepare(picture, VISION_MAX_PIXELS)]
    return [*segments, prompt or " "]


def reference_segments(prompt: str, references: list[Shown]) -> list:
    segments: list = []
    count = {"image": 0, "video": 0, "audio": 0}

    def label(kind: str, word: str) -> str:
        count[kind] += 1
        return f"<{word} {count[kind]}>: "

    for reference in references:
        if reference.kind == "image":
            segments += [label("image", "Picture"), prepare(reference.picture, VISION_MAX_PIXELS)]
        elif reference.kind == "audio":
            segments.append(label("audio", "Audio"))
        else:
            if reference.has_audio:
                segments.append(label("audio", "Audio"))
            segments.append(label("video", "Video"))
            frames, times = sampled_frames(reference.frames)
            for block, time in zip(prepare_frames(frames, *_VIDEO_AREA), times):
                segments += [f"<{time:.1f} seconds>", block]
    return [*segments, prompt or " "]


@torch.no_grad()
def encode(encoder: H3TextEncoder, segments: list) -> tuple[Tensor, Tensor]:
    return encoder.encode_segments(segments)
