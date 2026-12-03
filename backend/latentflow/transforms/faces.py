"""Face detection for content aware operations, with the detector loaded once."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from PIL import Image


@lru_cache(maxsize=1)
def _detector():
    from latentflow.models.common.downloads import fetch_file
    from latentflow.models.face.detector import load_detector

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_detector(fetch_file("py-feat/retinaface", "mobilenet0.25_Final.pth"), device), device


def find_face(image: Image.Image, threshold: float) -> tuple[float, float, float, float] | None:
    """(x1, y1, x2, y2) in pixels of the most confident face, or None."""
    model, device = _detector()
    small = image.convert("RGB")
    scale = min(1.0, 1024 / max(small.size))
    if scale < 1.0:
        small = small.resize((round(small.width * scale), round(small.height * scale)), Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.asarray(small, dtype=np.float32).copy()).permute(2, 0, 1)[None].to(device) / 255.0
    found = model.best_face(pixels, threshold)
    if found is None:
        return None
    return tuple(float(v) / scale for v in found[0])
