"""Reading sound tracks with PyAV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from latentflow.engine.media import AUDIO_EXTS

__all__ = ["AUDIO_EXTS", "load_audio"]


def load_audio(path: Path, rate: int, start: float = 0.0, seconds: float | None = None) -> torch.Tensor | None:
    """Stereo waveform (2, samples) in [-1, 1] at ``rate``; None if the file has no sound."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=rate)
        pieces = []
        for frame in container.decode(audio=0):
            pieces += [r.to_ndarray() for r in resampler.resample(frame)]
        pieces += [r.to_ndarray() for r in resampler.resample(None)]
    if not pieces:
        return None
    wave = torch.from_numpy(np.concatenate(pieces, axis=1).astype(np.float32))
    first = int(round(start * rate))
    wave = wave[:, first:] if seconds is None else wave[:, first : first + int(round(seconds * rate))]
    return wave if wave.shape[1] else None
