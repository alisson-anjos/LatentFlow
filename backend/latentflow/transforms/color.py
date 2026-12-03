"""Tone and colour adjustments. Alpha channels pass through untouched."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from latentflow.transforms.base import ImageOp, choice, flag, image_op, integer, keep_alpha, number, text


class _Colour(ImageOp):
    family = "Image · Adjust"
    icon = "sliders"
    accent = "#f59e0b"
    on_guides = False

    def work(self, image: Image.Image, p: dict, rng) -> Image.Image:
        raise NotImplementedError

    def apply(self, image, p, rng):
        return keep_alpha(image, lambda rgb: self.work(rgb, p, rng))


def _array(image: Image.Image) -> np.ndarray:
    return np.asarray(image, dtype=np.float32) / 255.0


def _picture(values: np.ndarray) -> Image.Image:
    return Image.fromarray((values.clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB")


@image_op
class BrightnessContrast(_Colour):
    name, title = "image_brightness_contrast", "Brightness & Contrast"
    description = "Scales brightness and contrast, optionally with random variation."
    params = (number("brightness", "Brightness", 1.0, 0.0, 3.0), number("contrast", "Contrast", 1.0, 0.0, 3.0),
              number("jitter", "Random variation", 0.0, 0.0, 1.0))

    def work(self, image, p, rng):
        spread = p["jitter"]
        image = ImageEnhance.Brightness(image).enhance(max(0.0, p["brightness"] + rng.uniform(-spread, spread)))
        return ImageEnhance.Contrast(image).enhance(max(0.0, p["contrast"] + rng.uniform(-spread, spread)))


@image_op
class HueSaturation(_Colour):
    name, title = "image_hue_saturation", "Hue & Saturation"
    description = "Rotates the hue and scales the saturation."
    params = (number("hue", "Hue shift (degrees)", 0.0, -180.0, 180.0, 1.0), number("saturation", "Saturation", 1.0, 0.0, 3.0))

    def work(self, image, p, rng):
        if p["hue"]:
            hsv = np.asarray(image.convert("HSV")).copy()
            hsv[..., 0] = (hsv[..., 0].astype(np.int32) + round(p["hue"] / 360.0 * 256)) % 256
            image = Image.fromarray(hsv, "HSV").convert("RGB")
        return ImageEnhance.Color(image).enhance(p["saturation"])


@image_op
class Levels(_Colour):
    name, title = "image_levels", "Levels"
    description = "Remaps the black point, white point and midtones."
    params = (number("black", "Black point", 0.0, 0.0, 0.99, 0.01), number("white", "White point", 1.0, 0.01, 1.0, 0.01),
              number("gamma", "Midtone gamma", 1.0, 0.1, 5.0))

    def work(self, image, p, rng):
        values = ((_array(image) - p["black"]) / max(1e-3, p["white"] - p["black"])).clip(0.0, 1.0)
        return _picture(values ** (1.0 / p["gamma"]))


@image_op
class StretchContrast(_Colour):
    name, title = "image_auto_contrast", "Auto Contrast"
    description = "Stretches the histogram, ignoring a small share of the darkest and brightest pixels."
    params = (number("cutoff", "Ignored share (%)", 0.5, 0.0, 20.0, 0.1), flag("equalize", "Histogram equalisation", False))

    def work(self, image, p, rng):
        return ImageOps.equalize(image) if p["equalize"] else ImageOps.autocontrast(image, cutoff=p["cutoff"])


@image_op
class Invert(_Colour):
    name, title = "image_invert", "Invert Colour"
    description = "Photographic negative."

    def work(self, image, p, rng):
        return ImageOps.invert(image)


@image_op
class Grayscale(_Colour):
    name, title = "image_grayscale", "Grayscale"
    description = "Removes colour (still three channels)."
    params = (number("amount", "Amount", 1.0, 0.0, 1.0),)

    def work(self, image, p, rng):
        return Image.blend(image, ImageOps.grayscale(image).convert("RGB"), p["amount"])


@image_op
class Threshold(_Colour):
    name, title = "image_threshold", "Threshold"
    description = "Black and white by a fixed level, by Otsu's method or relative to the neighbourhood."
    params = (choice("method", "Method", ("fixed", "otsu", "adaptive")),
              number("level", "Level", 0.5, 0.0, 1.0, 0.01, visible_when={"method": ["fixed"]}),
              integer("radius", "Neighbourhood radius", 15, 1, 200, visible_when={"method": ["adaptive"]}),
              number("offset", "Offset", 0.02, -0.5, 0.5, 0.01, visible_when={"method": ["adaptive"]}),
              flag("inverted", "Invert result", False))

    def work(self, image, p, rng):
        from PIL import ImageFilter

        gray = ImageOps.grayscale(image)
        values = np.asarray(gray, dtype=np.float32) / 255.0
        if p["method"] == "adaptive":
            mask = values > np.asarray(gray.filter(ImageFilter.BoxBlur(p["radius"])), dtype=np.float32) / 255.0 - p["offset"]
        else:
            level = p["level"]
            if p["method"] == "otsu":
                histogram = np.bincount(np.asarray(gray).ravel(), minlength=256).astype(np.float64)
                weight = histogram.cumsum()
                mean = (histogram * np.arange(256)).cumsum()
                between = (mean[-1] * weight - mean * weight[-1]) ** 2 / np.maximum(weight * (weight[-1] - weight), 1)
                level = float(between.argmax()) / 255.0
            mask = values > level
        return Image.fromarray(((mask ^ p["inverted"]) * 255).astype(np.uint8), "L").convert("RGB")


@image_op
class ColorMatch(_Colour):
    name, title = "image_color_match", "Color Match"
    description = "Gives every picture the colour statistics of a reference picture."
    params = (text("reference", "Reference image path", "", placeholder="./workspace/datasets/reference.png"),
              number("strength", "Strength", 1.0, 0.0, 1.0))
    needs_prepare = True

    def prepare(self, image, p):
        path = Path(str(p["reference"])).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[3] / path
        if not str(p["reference"]).strip() or not path.is_file():
            raise RuntimeError(f"Color Match: reference image not found: '{p['reference']}'.")
        with Image.open(path) as source:
            values = _array(source.convert("RGB")).reshape(-1, 3)
        return {**p, "mean": tuple(float(v) for v in values.mean(0)), "std": tuple(float(v) for v in values.std(0))}

    def work(self, image, p, rng):
        values = _array(image)
        mean, std = values.reshape(-1, 3).mean(0), values.reshape(-1, 3).std(0)
        matched = (values - mean) / np.maximum(std, 1e-5) * np.asarray(p["std"]) + np.asarray(p["mean"])
        return _picture(values + (matched - values) * p["strength"])
