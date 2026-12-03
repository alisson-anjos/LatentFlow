"""Pictures to the flat patch sequence the vision tower reads."""

from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image
from torch import Tensor

PATCH, MERGE, TEMPORAL = 16, 2, 2
MIN_PIXELS = 65_536
#: enough detail for captioning while keeping the token count modest
MAX_PIXELS = 1280 * 32 * 32


def smart_resize(height: int, width: int, factor: int = PATCH * MERGE, low: int = MIN_PIXELS,
                 high: int = MAX_PIXELS) -> tuple[int, int]:
    """Both sides multiples of ``factor`` with the area between ``low`` and ``high``."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("Aspect ratios above 200 are not supported.")
    rows, cols = round(height / factor) * factor, round(width / factor) * factor
    if rows * cols > high:
        scale = math.sqrt(height * width / high)
        rows, cols = max(factor, math.floor(height / scale / factor) * factor), max(factor, math.floor(width / scale / factor) * factor)
    elif rows * cols < low:
        scale = math.sqrt(low / (height * width))
        rows, cols = math.ceil(height * scale / factor) * factor, math.ceil(width * scale / factor) * factor
    return rows, cols


def patchify(pixels: Tensor) -> tuple[Tensor, tuple[int, int]]:
    """(3, H, W) in [-1, 1] -> (patches, 3 * 2 * 16 * 16) ordered in 2x2 merge groups, and the patch grid."""
    channels, height, width = pixels.shape
    rows, cols = height // PATCH, width // PATCH
    blocks = pixels.reshape(channels, rows // MERGE, MERGE, PATCH, cols // MERGE, MERGE, PATCH)
    blocks = blocks.permute(1, 4, 2, 5, 0, 3, 6)
    blocks = blocks.unsqueeze(5).expand(-1, -1, -1, -1, -1, TEMPORAL, -1, -1)  # a still picture fills both frames
    return blocks.reshape(rows * cols, channels * TEMPORAL * PATCH * PATCH), (rows, cols)


def prepare(image: Image.Image, max_pixels: int = MAX_PIXELS) -> tuple[Tensor, tuple[int, int]]:
    rows, cols = smart_resize(image.height, image.width, high=max_pixels)
    resized = image.convert("RGB").resize((cols, rows), Image.Resampling.BICUBIC)
    pixels = torch.from_numpy(np.asarray(resized, dtype=np.float32).copy()).permute(2, 0, 1) / 127.5 - 1.0
    return patchify(pixels)


def video_size(frames: int, height: int, width: int, low: int, high: int, factor: int = PATCH * MERGE) -> tuple[int, int]:
    """Frame size for a video, with the area times the frame count between ``low`` and ``high``."""
    rows, cols = round(height / factor) * factor, round(width / factor) * factor
    steps = max(TEMPORAL, round(frames / TEMPORAL) * TEMPORAL)
    if steps * rows * cols > high:
        scale = math.sqrt(frames * height * width / high)
        rows, cols = max(factor, math.floor(height / scale / factor) * factor), max(factor, math.floor(width / scale / factor) * factor)
    elif steps * rows * cols < low:
        scale = math.sqrt(low / (frames * height * width))
        rows, cols = math.ceil(height * scale / factor) * factor, math.ceil(width * scale / factor) * factor
    return rows, cols


def prepare_frames(frames: list[Image.Image], low: int, high: int) -> list[tuple[Tensor, tuple[int, int]]]:
    """Sampled video frames -> one (patches, grid) block per pair of frames (an odd last frame is repeated)."""
    rows, cols = video_size(len(frames), frames[0].height, frames[0].width, low, high)
    if len(frames) % TEMPORAL:
        frames = [*frames, frames[-1]]
    pictures = []
    for frame in frames:
        resized = frame.convert("RGB").resize((cols, rows), Image.Resampling.BICUBIC)
        pictures.append(torch.from_numpy(np.asarray(resized, dtype=np.float32).copy()).permute(2, 0, 1) / 127.5 - 1.0)
    blocks = []
    for first, second in zip(pictures[::2], pictures[1::2]):
        one, grid = patchify(first)
        two, _ = patchify(second)
        half = one.shape[1] // (3 * TEMPORAL)  # values of one frame within a patch, per colour
        one, two = one.reshape(one.shape[0], 3, TEMPORAL, half), two.reshape(two.shape[0], 3, TEMPORAL, half)
        blocks.append((torch.cat((one[:, :, :1], two[:, :, :1]), dim=2).reshape(grid[0] * grid[1], -1), grid))
    return blocks
