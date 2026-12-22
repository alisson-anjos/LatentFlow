"""The packed sequence of MiniMax-H3 video: where every row sits and its rotary position.

``[text | guides | references in order | audio | video]``. A *guide* is anchored on the timeline of the generated
video (it shares its clock and picture grid from a chosen frame on); FL2VA keyframes are guides of one frame.
A *reference* gets its own place on the clock before the video.
The first rotary axis is a media clock that continues after the text; the other two are the picture axes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

_FRAMES_PER_STEP = (1, 4, 4, 4, 4)
_RESCALE = 5.0 / 3.0  # clock units per video frame (40 audio steps against 24 frames)
STEREO = 2
VIDEO_TAG, TEXT_TAG, AUDIO_TAG = 0, 1, 2


@dataclass
class Reference:
    """Sizes of one reference: latent (steps, height, width) of its picture and latent steps of its sound."""

    kind: str  # image | video | audio
    shape: tuple[int, int, int] | None = None
    audio_steps: int = 0


@dataclass
class Guide:
    """Media anchored at a frame of the generated video: latent steps of its picture and of its sound."""

    frame: int = 0
    steps: int = 0  # latent steps of the picture (0: sound only), always on the target's grid
    audio_steps: int = 0


@dataclass
class Sequence:
    positions: Tensor  # (rows, 3)
    tags: Tensor
    text_rows: Tensor
    video_rows: Tensor  # condition rows first, then the generated video
    audio_rows: Tensor
    video_conditions: int
    audio_conditions: int
    rows: int


def _axis(size: int, side: float) -> np.ndarray:
    ratio = size / side
    return np.linspace((1.0 - ratio) / 2.0, (1.0 + ratio) / 2.0, size // 2, endpoint=False) * 32


def _frame(height: int, width: int) -> tuple[Tensor, np.ndarray]:
    side = math.sqrt(height * width)
    across = _axis(width, side)
    h, w = np.meshgrid(_axis(height, side), across, indexing="ij")
    return torch.from_numpy(np.stack((h.reshape(-1), w.reshape(-1)), axis=-1)), across


def _spans(steps: int) -> Tensor:
    return torch.tensor([_RESCALE * _FRAMES_PER_STEP[k % 5] for k in range(steps)], dtype=torch.float64)


class _Builder:
    def __init__(self, text_tags: Tensor) -> None:
        words = text_tags.shape[0]
        positions = torch.zeros(words, 3, dtype=torch.float64)
        positions[:, 0] = torch.arange(words, dtype=torch.float64)
        self.positions = [positions]
        self.tags = [text_tags.long().cpu()]
        self.video: list[Tensor] = []
        self.audio: list[Tensor] = []
        self.rows = words
        self.words = words

    def _add(self, positions: Tensor, tag: int, into: list[Tensor]) -> None:
        count = positions.shape[0]
        self.positions.append(positions)
        self.tags.append(torch.full((count,), tag, dtype=torch.long))
        into.append(torch.arange(self.rows, self.rows + count))
        self.rows += count

    def picture(self, height: int, width: int, time: float) -> None:
        """One still picture at one moment of the clock."""
        frame, _ = _frame(height, width)
        positions = torch.empty(frame.shape[0], 3, dtype=torch.float64)
        positions[:, 0], positions[:, 1:] = time, frame
        self._add(positions, VIDEO_TAG, self.video)

    def video_frames(self, steps: int, height: int, width: int, origin: float, groups=None) -> None:
        """``groups`` (``video_patches.Groups``): coarser tokens, each at the mean of the positions it covers."""
        frame, _ = _frame(height, width)
        spans = _spans(steps)
        clock = origin + torch.cat((torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)))
        positions = torch.empty(steps, frame.shape[0], 3, dtype=torch.float64)
        positions[:, :, 0], positions[:, :, 1:] = clock[:, None], frame[None]
        positions = positions.reshape(-1, 3)
        self._add(positions if groups is None else groups.positions(positions), VIDEO_TAG, self.video)

    def sound(self, steps: int, across: np.ndarray, origin: float) -> None:
        """Both channels share the clock; they sit at the two edges of the width axis."""
        positions = torch.zeros(steps * STEREO, 3, dtype=torch.float64)
        positions[:, 0] = (origin + torch.arange(steps, dtype=torch.float64)).repeat(STEREO)
        positions[:, 2] = torch.cat((torch.full((steps,), float(across[0])), torch.full((steps * (STEREO - 1),), float(across[-1]))))
        self._add(positions, AUDIO_TAG, self.audio)

    def build(self, video_conditions: int, audio_conditions: int, device: torch.device) -> Sequence:
        join = lambda parts: torch.cat(parts).to(device) if parts else torch.zeros(0, dtype=torch.long, device=device)
        return Sequence(torch.cat(self.positions).float().to(device), torch.cat(self.tags).to(device),
                        torch.arange(self.words, device=device), join(self.video), join(self.audio),
                        video_conditions, audio_conditions, self.rows)


def _span(reference: Reference) -> float:
    """How far a reference moves the clock."""
    if reference.kind == "image":
        return 1.0
    if reference.kind == "audio":
        return float(reference.audio_steps)
    if reference.kind == "video":
        return max(float(reference.audio_steps), float(_spans(reference.shape[0]).sum()))
    raise ValueError(f"Unknown reference kind '{reference.kind}'.")


def packed_sequence(text_tags: Tensor, video: tuple[int, int, int], audio_steps: int, device: torch.device,
                    guides: list[Guide] | None = None, references: list[Reference] | None = None,
                    groups=None) -> Sequence:
    """``video``: latent (steps, height, width) of the generated video; ``groups``: its tokens under a Patch Plan."""
    guides, references = guides or [], references or []
    builder = _Builder(text_tags)
    _, height, width = video
    _, target_across = _frame(height, width)
    start = float(builder.words) + sum(_span(r) for r in references)  # where the generated video begins
    video_conditions = audio_conditions = 0
    for guide in guides:
        origin = start + _RESCALE * guide.frame
        if guide.steps:
            builder.video_frames(guide.steps, height, width, origin)
            video_conditions += guide.steps * (height // 2) * (width // 2)
        if guide.audio_steps:
            builder.sound(guide.audio_steps, target_across, origin)
            audio_conditions += guide.audio_steps * STEREO
    clock = float(builder.words)
    for reference in references:
        if reference.kind == "image":
            _, h, w = reference.shape
            builder.picture(h, w, clock)
            video_conditions += (h // 2) * (w // 2)
        elif reference.kind == "video":
            t, h, w = reference.shape
            if reference.audio_steps:
                _, across = _frame(h, w)
                builder.sound(reference.audio_steps, across, clock)
                audio_conditions += reference.audio_steps * STEREO
            builder.video_frames(t, h, w, clock)
            video_conditions += t * (h // 2) * (w // 2)
        else:
            builder.sound(reference.audio_steps, target_across, clock)
            audio_conditions += reference.audio_steps * STEREO
        clock += _span(reference)
    builder.sound(audio_steps, target_across, start)
    builder.video_frames(video[0], height, width, start, groups)
    return builder.build(video_conditions, audio_conditions, device)


def patchify_video(latent: Tensor) -> Tensor:
    """(1, C, T, H, W) -> (T * H/2 * W/2, 4 C)."""
    _, channels, steps, height, width = latent.shape
    parts = latent.reshape(channels, steps, height // 2, 2, width // 2, 2).permute(1, 2, 4, 0, 3, 5)
    return parts.reshape(steps * (height // 2) * (width // 2), channels * 4)


def unpatchify_video(rows: Tensor, steps: int, height: int, width: int) -> Tensor:
    channels = rows.shape[-1] // 4
    parts = rows.reshape(steps, height // 2, width // 2, channels, 2, 2).permute(3, 0, 1, 4, 2, 5)
    return parts.reshape(1, channels, steps, height, width)


def pack_audio(latent: Tensor) -> Tensor:
    """(stereo, 32, steps) -> (stereo * steps, 32), one channel after the other."""
    return latent.permute(0, 2, 1).reshape(-1, latent.shape[1])


def unpack_audio(rows: Tensor, steps: int) -> Tensor:
    return rows.reshape(STEREO, steps, rows.shape[-1]).permute(0, 2, 1)
