from __future__ import annotations

import math
import torch
from PIL import Image, ImageOps

PHASE_VERSION = "h3_source_phase_v1"


def keep_aspect_guide_size(
    src_width: int,
    src_height: int,
    target_height: int,
    target_width: int,
    factor: int = 1,
    multiple: int = 32,
) -> tuple[int, int]:
    """Computes guide canvas (h, w) preserving source aspect ratio at target area / factor^2 on the /32 grid."""
    scale = math.sqrt((target_height * target_width) / float(factor * factor) / max(1, src_width * src_height))
    h = max(multiple, round(src_height * scale / multiple) * multiple)
    w = max(multiple, round(src_width * scale / multiple) * multiple)
    return h, w


def prepare_guide_image(
    image: Image.Image,
    target_height: int,
    target_width: int,
    factor: int = 1,
    keep_aspect: bool = False,
) -> Image.Image:
    """Prepares a guide/control image on the /32 patch grid (either aspect-preserved or target-aligned)."""
    img = ImageOps.exif_transpose(image).convert("RGB")
    if keep_aspect:
        h, w = keep_aspect_guide_size(img.width, img.height, target_height, target_width, factor=factor)
        return img if img.size == (w, h) else img.resize((w, h), Image.Resampling.LANCZOS)
    fitted = ImageOps.fit(img, (target_width, target_height), Image.Resampling.BICUBIC)
    return fitted.resize((max(32, target_width // factor), max(32, target_height // factor)), Image.Resampling.LANCZOS)


def shift_reference_positions(
    ref_positions: torch.Tensor,
    target_positions: torch.Tensor,
    layout: str = "overlap",
    margin: float = 0.0,
) -> torch.Tensor:
    """Adjusts (S, 3) RoPE (t, h, w) coordinates for guide/reference latents.
    - 'overlap' / 'native': keeps coordinates aligned with target (pixel-aligned IC-LoRA guide).
    - 'sidecar': places guide/ref to the right of target's max W coordinate + 1 patch step + margin, vertically centered.
    """
    if layout in ("native", "overlap"):
        return ref_positions
    if layout != "sidecar":
        raise ValueError(f"Unsupported guide/reference RoPE layout: {layout}")
    out = ref_positions.clone()
    widths = torch.unique(target_positions[:, 2], sorted=True)
    step = float(widths[1] - widths[0]) if widths.numel() > 1 else 1.0
    out[:, 2] += target_positions[:, 2].max() + step + margin - ref_positions[:, 2].min()
    out[:, 1] += (target_positions[:, 1].min() + target_positions[:, 1].max() - ref_positions[:, 1].min() - ref_positions[:, 1].max()) / 2.0
    return out


def add_source_phase(
    angles: torch.Tensor,
    source_values: torch.Tensor | None,
    theta: float = 10000.0,
) -> torch.Tensor:
    """Composes h3_source_phase_v1 onto duplicated rotary angles (..., S, 2*D).
    Tokens with source_value == 0 (target + text) remain bit-identical.
    """
    if source_values is None or not torch.count_nonzero(source_values):
        return angles
    half = angles.shape[-1] // 2
    rates = theta ** (-torch.arange(half, device=angles.device, dtype=torch.float32) / half)
    phase = source_values.to(device=angles.device, dtype=torch.float32)[..., None] * rates
    return angles + torch.cat((phase, phase), dim=-1)
