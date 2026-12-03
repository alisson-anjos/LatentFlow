"""The same sample with and without the adapter, side by side: what the training changed, at a glance."""

from __future__ import annotations

from PIL import Image, ImageDraw


def side_by_side(base: Image.Image, trained: Image.Image, step: int) -> Image.Image:
    """``base`` on the left, ``trained`` on the right, each captioned."""
    trained = trained.convert("RGB")
    base = base.convert("RGB").resize(trained.size)
    strip = max(18, trained.height // 28)
    canvas = Image.new("RGB", (trained.width * 2, trained.height + strip), (12, 14, 20))
    canvas.paste(base, (0, strip))
    canvas.paste(trained, (trained.width, strip))
    draw = ImageDraw.Draw(canvas)
    for x, text in ((8, "base model (adapter off)"), (trained.width + 8, f"with the adapter, step {step}")):
        draw.text((x, max(2, strip // 2 - 6)), text, fill=(220, 226, 238))
    return canvas
