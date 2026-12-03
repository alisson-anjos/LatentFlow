"""Reference-based image quality metrics computed from pixels."""

from __future__ import annotations

import numpy as np
from PIL import Image


def _gray(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float64)


def psnr(reference: Image.Image, other: Image.Image) -> float:
    """Peak signal-to-noise ratio in dB over RGB; identical images are capped at 100 dB."""
    a = np.asarray(reference.convert("RGB"), dtype=np.float64)
    b = np.asarray(other.convert("RGB"), dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    return 100.0 if mse == 0 else float(min(100.0, 10.0 * np.log10(255.0**2 / mse)))


def _window_mean(x: np.ndarray, size: int) -> np.ndarray:
    integral = np.pad(x, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    total = integral[size:, size:] - integral[:-size, size:] - integral[size:, :-size] + integral[:-size, :-size]
    return total / (size * size)


def ssim(reference: Image.Image, other: Image.Image, window: int = 7) -> float:
    """Structural similarity (uniform window) on luminance."""
    a, b = _gray(reference), _gray(other)
    size = min(window, *a.shape)
    mu_a, mu_b = _window_mean(a, size), _window_mean(b, size)
    var_a = _window_mean(a * a, size) - mu_a**2
    var_b = _window_mean(b * b, size) - mu_b**2
    cov = _window_mean(a * b, size) - mu_a * mu_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    score = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return float(score.mean())
