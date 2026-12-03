"""Transparency and channels."""

from __future__ import annotations

import numpy as np
from PIL import Image

from latentflow.transforms.base import ImageOp, choice, flag, image_op, number, parse_colour, text


class _Channels(ImageOp):
    family = "Image · Channels"
    icon = "layers"
    accent = "#34d399"


@image_op
class Background(_Channels):
    name, title = "image_background", "Replace Transparency"
    description = "Composites transparent pictures over a colour (or just drops the alpha channel)."
    params = (choice("mode", "Mode", ("over_colour", "drop_alpha")),
              text("colour", "Background colour", "#ffffff", visible_when={"mode": ["over_colour"]}))

    def apply(self, image, p, rng):
        if image.mode != "RGBA" or p["mode"] == "drop_alpha":
            return image.convert("RGB")
        canvas = Image.new("RGB", image.size, parse_colour(p["colour"]))
        canvas.paste(image, mask=image.getchannel("A"))
        return canvas


@image_op
class ChromaKey(_Channels):
    name, title = "image_chroma_key", "Chroma Key"
    description = "Makes pixels close to a key colour transparent."
    params = (text("colour", "Key colour", "#00ff00"), number("tolerance", "Tolerance", 0.25, 0.0, 1.0, 0.01),
              number("softness", "Edge softness", 0.1, 0.0, 1.0, 0.01))

    def apply(self, image, p, rng):
        values = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        key = np.asarray(parse_colour(p["colour"]), dtype=np.float32) / 255.0
        distance = np.linalg.norm(values - key, axis=2) / np.sqrt(3.0)
        alpha = np.clip((distance - p["tolerance"]) / max(1e-4, p["softness"]), 0.0, 1.0)
        out = image.convert("RGBA")
        previous = np.asarray(out.getchannel("A"), dtype=np.float32) / 255.0
        out.putalpha(Image.fromarray((np.minimum(alpha, previous) * 255 + 0.5).astype(np.uint8), "L"))
        return out


@image_op
class ExtractChannel(_Channels):
    name, title = "image_extract_channel", "Extract Channel"
    description = "Shows one channel (red, green, blue, alpha or luminance) as a grey picture."
    params = (choice("channel", "Channel", ("alpha", "red", "green", "blue", "luminance")), flag("inverted", "Invert", False))
    on_guides = False

    def apply(self, image, p, rng):
        name = p["channel"]
        if name == "luminance":
            plane = image.convert("L")
        else:
            plane = image.convert("RGBA").getchannel({"red": "R", "green": "G", "blue": "B", "alpha": "A"}[name])
        if p["inverted"]:
            plane = plane.point(lambda v: 255 - v)
        return plane.convert("RGB")


@image_op
class AlphaOpacity(_Channels):
    name, title = "image_opacity", "Opacity"
    description = "Scales the alpha channel (adds one if the picture is opaque)."
    params = (number("opacity", "Opacity", 1.0, 0.0, 1.0),)

    def apply(self, image, p, rng):
        out = image.convert("RGBA")
        out.putalpha(out.getchannel("A").point(lambda v: int(v * p["opacity"] + 0.5)))
        return out
