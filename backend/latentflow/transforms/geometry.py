"""Operations that change size, framing or orientation."""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from latentflow.transforms.base import ImageOp, choice, flag, image_op, integer, keep_alpha, number, parse_colour, text

_FILTERS = {"lanczos": Image.Resampling.LANCZOS, "bicubic": Image.Resampling.BICUBIC,
            "bilinear": Image.Resampling.BILINEAR, "nearest": Image.Resampling.NEAREST, "box": Image.Resampling.BOX}
_ANCHORS = {"center": (0.5, 0.5), "top": (0.5, 0.0), "bottom": (0.5, 1.0), "left": (0.0, 0.5), "right": (1.0, 0.5),
            "top_left": (0.0, 0.0), "top_right": (1.0, 0.0), "bottom_left": (0.0, 1.0), "bottom_right": (1.0, 1.0)}


def _snap(value: float, multiple: int) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)


class _Geometry(ImageOp):
    family = "Image · Dimension"
    icon = "maximize"
    accent = "#38bdf8"


@image_op
class Resize(_Geometry):
    name, title = "image_resize", "Resize / Fit"
    description = "Resize by longest or shortest side, exact size, megapixels or scale factor; sides can be snapped to a multiple."
    params = (
        choice("mode", "Mode", ("longest_side", "shortest_side", "exact", "megapixels", "scale")),
        integer("side", "Side (px)", 1024, 16, 8192, 16, visible_when={"mode": ["longest_side", "shortest_side"]}),
        integer("width", "Width", 1024, 16, 8192, 16, visible_when={"mode": ["exact"]}),
        integer("height", "Height", 1024, 16, 8192, 16, visible_when={"mode": ["exact"]}),
        number("megapixels", "Megapixels", 1.0, 0.05, 32.0, visible_when={"mode": ["megapixels"]}),
        number("scale", "Scale", 0.5, 0.05, 8.0, visible_when={"mode": ["scale"]}),
        choice("fit", "Fit (exact size)", ("crop", "pad", "stretch"), visible_when={"mode": ["exact"]}),
        integer("multiple", "Snap sides to multiple of", 16, 1, 128),
        choice("resample", "Resampling", tuple(_FILTERS)),
        flag("only_shrink", "Never upscale", False),
        text("pad_colour", "Pad colour", "#000000", visible_when={"fit": ["pad"]}),
    )

    def size(self, width: int, height: int, p: dict[str, Any]) -> tuple[int, int]:
        multiple = max(1, int(p["multiple"]))
        mode = p["mode"]
        if mode == "exact":
            return _snap(p["width"], multiple), _snap(p["height"], multiple)
        if mode in ("longest_side", "shortest_side"):
            reference = max(width, height) if mode == "longest_side" else min(width, height)
            factor = p["side"] / reference
        elif mode == "megapixels":
            factor = math.sqrt(p["megapixels"] * 1024 * 1024 / (width * height))
        else:
            factor = float(p["scale"])
        if p["only_shrink"]:
            factor = min(1.0, factor)
        return _snap(width * factor, multiple), _snap(height * factor, multiple)

    def apply(self, image, p, rng):
        target = self.size(image.width, image.height, p)
        method = _FILTERS[p["resample"]]
        if p["mode"] == "exact" and p["fit"] == "crop":
            return ImageOps.fit(image, target, method=method)
        if p["mode"] == "exact" and p["fit"] == "pad":
            return ImageOps.pad(image, target, method=method, color=parse_colour(p["pad_colour"]))
        return image.resize(target, method)


@image_op
class Crop(_Geometry):
    name, title = "image_crop", "Crop"
    description = "Crop to an aspect ratio or to an exact size, anchored at the centre, an edge, a corner or a random place (the same for a clip and its guides)."
    params = (
        choice("mode", "Mode", ("aspect", "size", "margins")),
        text("aspect", "Aspect (W:H)", "1:1", visible_when={"mode": ["aspect"]}),
        integer("width", "Width", 1024, 1, 8192, visible_when={"mode": ["size"]}),
        integer("height", "Height", 1024, 1, 8192, visible_when={"mode": ["size"]}),
        number("margin", "Margin to remove (fraction)", 0.05, 0.0, 0.45, 0.01, visible_when={"mode": ["margins"]}),
        choice("anchor", "Anchor", (*_ANCHORS, "random"), visible_when={"mode": ["aspect", "size"]}),
    )

    def size(self, width, height, p):
        if p["mode"] == "margins":
            return max(1, int(width * (1 - 2 * p["margin"]))), max(1, int(height * (1 - 2 * p["margin"])))
        if p["mode"] == "size":
            return min(width, int(p["width"])), min(height, int(p["height"]))
        try:
            a, b = (float(v) for v in str(p["aspect"]).split(":"))
            ratio = a / b
        except (ValueError, ZeroDivisionError) as exc:
            raise RuntimeError(f"Aspect '{p['aspect']}' must look like 16:9.") from exc
        return (width, max(1, round(width / ratio))) if width / height < ratio else (max(1, round(height * ratio)), height)

    def apply(self, image, p, rng):
        w, h = self.size(image.width, image.height, p)
        if p["mode"] == "margins":
            ax, ay = 0.5, 0.5
        else:
            ax, ay = (rng.random(), rng.random()) if p["anchor"] == "random" else _ANCHORS[p["anchor"]]
        x, y = round((image.width - w) * ax), round((image.height - h) * ay)
        return image.crop((x, y, x + w, y + h))


class _BoxCrop(_Geometry):
    """Crops to a box (fractions of the picture) found on the target and reused for its guides."""

    needs_prepare = True

    def size(self, width, height, p):
        x1, y1, x2, y2 = p.get("box") or (0.0, 0.0, 1.0, 1.0)
        return max(1, round((x2 - x1) * width)), max(1, round((y2 - y1) * height))

    def apply(self, image, p, rng):
        x1, y1, x2, y2 = p.get("box") or (0.0, 0.0, 1.0, 1.0)
        left, top = round(x1 * image.width), round(y1 * image.height)
        w, h = self.size(image.width, image.height, p)
        return image.crop((left, top, left + w, top + h))


@image_op
class CropToContent(_BoxCrop):
    name, title = "image_crop_content", "Crop to Content"
    description = "Removes flat or transparent borders around the subject."
    params = (number("tolerance", "Border tolerance", 0.04, 0.0, 0.5, 0.01),
              integer("padding", "Keep padding (px)", 0, 0, 512))

    def prepare(self, image, p):
        if image.mode == "RGBA" and image.getchannel("A").getextrema()[0] < 250:
            mask = np.asarray(image.getchannel("A")) > p["tolerance"] * 255
        else:
            pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
            mask = np.abs(pixels - pixels[0, 0]).max(axis=2) > p["tolerance"]
        if not mask.any():
            return {**p, "box": (0.0, 0.0, 1.0, 1.0)}
        rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
        pad = int(p["padding"])
        return {**p, "box": (max(0, cols[0] - pad) / image.width, max(0, rows[0] - pad) / image.height,
                             min(image.width, cols[-1] + 1 + pad) / image.width,
                             min(image.height, rows[-1] + 1 + pad) / image.height)}


@image_op
class FaceCrop(_BoxCrop):
    name, title = "image_crop_face", "Face Crop"
    description = "Finds the face (built-in RetinaFace) and crops a square around it. Pictures without a face stay whole."
    icon = "scan-face"
    params = (number("context", "Context around face", 2.0, 1.0, 6.0, 0.1),
              number("shift_up", "Shift toward hair", 0.1, -0.5, 0.5, 0.05),
              number("threshold", "Detection threshold", 0.6, 0.1, 0.99, 0.01))

    def prepare(self, image, p):
        from latentflow.transforms.faces import find_face

        face = find_face(image, float(p["threshold"]))
        if face is None:
            return {**p, "box": (0.0, 0.0, 1.0, 1.0)}
        x1, y1, x2, y2 = face
        side = min(max(x2 - x1, y2 - y1) * p["context"], image.width, image.height)
        cx = min(max((x1 + x2) / 2, side / 2), image.width - side / 2)
        cy = min(max((y1 + y2) / 2 - p["shift_up"] * (y2 - y1), side / 2), image.height - side / 2)
        return {**p, "box": ((cx - side / 2) / image.width, (cy - side / 2) / image.height,
                             (cx + side / 2) / image.width, (cy + side / 2) / image.height)}


@image_op
class Pad(_Geometry):
    name, title = "image_pad", "Pad / Border"
    description = "Adds a border, or pads the picture to a square."
    params = (choice("mode", "Mode", ("border", "square")),
              integer("pixels", "Border (px)", 32, 0, 2048, visible_when={"mode": ["border"]}),
              choice("fill", "Fill", ("colour", "edge", "reflect")),
              text("colour", "Colour", "#000000", visible_when={"fill": ["colour"]}))

    def size(self, width, height, p):
        if p["mode"] == "square":
            side = max(width, height)
            return side, side
        return width + 2 * int(p["pixels"]), height + 2 * int(p["pixels"])

    def apply(self, image, p, rng):
        w, h = self.size(image.width, image.height, p)
        left, top = (w - image.width) // 2, (h - image.height) // 2
        if p["fill"] == "colour":
            canvas = Image.new(image.mode, (w, h), parse_colour(p["colour"]))
            canvas.paste(image, (left, top))
            return canvas
        pad = ((top, h - image.height - top), (left, w - image.width - left), (0, 0))
        mode = "edge" if p["fill"] == "edge" else "symmetric"
        return Image.fromarray(np.pad(np.asarray(image), pad, mode=mode), image.mode)


@image_op
class Flip(_Geometry):
    name, title = "image_flip", "Flip"
    description = "Mirrors pictures horizontally or vertically, always or at random."
    icon = "flip-horizontal"
    params = (choice("direction", "Direction", ("horizontal", "vertical", "both")),
              number("probability", "Probability", 1.0, 0.0, 1.0))

    def apply(self, image, p, rng):
        if rng.random() >= p["probability"]:
            return image
        if p["direction"] in ("horizontal", "both"):
            image = ImageOps.mirror(image)
        if p["direction"] in ("vertical", "both"):
            image = ImageOps.flip(image)
        return image


@image_op
class Rotate(_Geometry):
    name, title = "image_rotate", "Rotate"
    description = "Rotates by a fixed angle, optionally with random jitter. Expanding keeps the whole picture."
    icon = "rotate-cw"
    params = (number("angle", "Angle (degrees)", 90.0, -360.0, 360.0, 1.0),
              number("jitter", "Random jitter (degrees)", 0.0, 0.0, 180.0, 1.0),
              flag("expand", "Expand canvas", True), text("colour", "Fill colour", "#000000"))

    def size(self, width, height, p):
        if not p["expand"]:
            return width, height
        return Image.new("1", (width, height)).rotate(p["angle"], expand=True).size

    def apply(self, image, p, rng):
        angle = p["angle"] + rng.uniform(-p["jitter"], p["jitter"])
        out = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=p["expand"], fillcolor=parse_colour(p["colour"]))
        wanted = self.size(image.width, image.height, p)
        return out if out.size == wanted else ImageOps.fit(out, wanted)


@image_op
class Shift(_Geometry):
    name, title = "image_shift", "Shift"
    description = "Moves the picture inside its frame; the uncovered area is filled or wraps around."
    params = (number("x", "Horizontal (fraction)", 0.0, -1.0, 1.0), number("y", "Vertical (fraction)", 0.0, -1.0, 1.0),
              flag("wrap", "Wrap around", False), text("colour", "Fill colour", "#000000", visible_when={"wrap": [False]}))

    def apply(self, image, p, rng):
        dx, dy = round(p["x"] * image.width), round(p["y"] * image.height)
        if p["wrap"]:
            return Image.fromarray(np.roll(np.asarray(image), (dy, dx), axis=(0, 1)), image.mode)
        canvas = Image.new(image.mode, image.size, parse_colour(p["colour"]))
        canvas.paste(image, (dx, dy))
        return canvas


@image_op
class Pixelate(_Geometry):
    name, title = "image_pixelate", "Pixelate / Degrade Resolution"
    description = "Shrinks and enlarges again: pixel art look, or low resolution inputs for restoration pairs."
    on_guides = False
    params = (integer("factor", "Factor", 4, 1, 64), choice("down", "Shrink with", tuple(_FILTERS), "box"),
              choice("up", "Enlarge with", tuple(_FILTERS), "nearest"))

    def apply(self, image, p, rng):
        factor = max(1, int(p["factor"]))
        small = image.resize((max(1, image.width // factor), max(1, image.height // factor)), _FILTERS[p["down"]])
        return small.resize(image.size, _FILTERS[p["up"]])
