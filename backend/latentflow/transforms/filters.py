"""Blur, sharpening, noise, edges and morphology."""

from __future__ import annotations

import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from latentflow.transforms.base import ImageOp, choice, flag, image_op, integer, keep_alpha, number


class _Filter(ImageOp):
    family = "Image · Filter"
    icon = "wand"
    accent = "#a78bfa"
    on_guides = False

    def work(self, image: Image.Image, p: dict, rng) -> Image.Image:
        raise NotImplementedError

    def apply(self, image, p, rng):
        return keep_alpha(image, lambda rgb: self.work(rgb, p, rng))


def _picture(values: np.ndarray) -> Image.Image:
    return Image.fromarray((values.clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB")


@image_op
class Blur(_Filter):
    name, title = "image_blur", "Blur"
    description = "Gaussian, box, median, lens-like (disc) or edge preserving blur."
    params = (choice("kind", "Kind", ("gaussian", "box", "median", "lens", "surface")),
              number("radius", "Radius (px)", 2.0, 0.0, 64.0, 0.5), number("jitter", "Random extra radius", 0.0, 0.0, 32.0, 0.5),
              number("range", "Edge sensitivity", 0.1, 0.01, 1.0, 0.01, visible_when={"kind": ["surface"]}))

    def work(self, image, p, rng):
        radius = p["radius"] + rng.uniform(0.0, p["jitter"])
        if radius <= 0:
            return image
        kind = p["kind"]
        if kind == "gaussian":
            return image.filter(ImageFilter.GaussianBlur(radius))
        if kind == "box":
            return image.filter(ImageFilter.BoxBlur(radius))
        if kind == "median":
            return image.filter(ImageFilter.MedianFilter(int(radius) * 2 + 1))
        reach = max(1, int(round(radius)))
        x = torch.from_numpy(np.asarray(image, dtype=np.float32).copy() / 255.0).permute(2, 0, 1)[None]
        if kind == "lens":
            grid = torch.arange(-reach, reach + 1, dtype=torch.float32)
            disc = ((grid[:, None] ** 2 + grid[None, :] ** 2) <= (reach + 0.5) ** 2).float()
            kernel = (disc / disc.sum()).expand(3, 1, -1, -1)
            out = F.conv2d(F.pad(x, (reach,) * 4, mode="replicate"), kernel, groups=3)
        else:  # surface: neighbours count only when their colour is close (bilateral with a flat window)
            reach = min(reach, 8)
            padded = F.pad(x, (reach,) * 4, mode="replicate")
            total, weight = torch.zeros_like(x), torch.zeros_like(x[:, :1])
            for dy in range(2 * reach + 1):
                for dx in range(2 * reach + 1):
                    other = padded[:, :, dy : dy + x.shape[2], dx : dx + x.shape[3]]
                    w = torch.exp(-((other - x) ** 2).sum(1, keepdim=True) / (2 * p["range"] ** 2))
                    total, weight = total + other * w, weight + w
            out = total / weight
        return _picture(out[0].permute(1, 2, 0).numpy())


@image_op
class Sharpen(_Filter):
    name, title = "image_sharpen", "Sharpen"
    description = "Unsharp mask or high boost."
    params = (choice("kind", "Kind", ("unsharp_mask", "high_boost")), number("amount", "Amount", 1.0, 0.0, 5.0, 0.1),
              number("radius", "Radius (px)", 2.0, 0.1, 32.0, 0.1))

    def work(self, image, p, rng):
        if p["kind"] == "unsharp_mask":
            return image.filter(ImageFilter.UnsharpMask(radius=p["radius"], percent=int(p["amount"] * 100), threshold=0))
        values = np.asarray(image, dtype=np.float32) / 255.0
        smooth = np.asarray(image.filter(ImageFilter.BoxBlur(p["radius"])), dtype=np.float32) / 255.0
        return _picture(values + p["amount"] * (values - smooth))


@image_op
class HighPass(_Filter):
    name, title = "image_high_pass", "High Pass"
    description = "Keeps only fine detail, around middle grey."
    params = (number("radius", "Radius (px)", 4.0, 0.5, 64.0, 0.5), number("gain", "Gain", 1.0, 0.1, 10.0, 0.1))

    def work(self, image, p, rng):
        values = np.asarray(image, dtype=np.float32) / 255.0
        smooth = np.asarray(image.filter(ImageFilter.GaussianBlur(p["radius"])), dtype=np.float32) / 255.0
        return _picture(0.5 + p["gain"] * (values - smooth))


@image_op
class AddNoise(_Filter):
    name, title = "image_add_noise", "Add Noise"
    description = "Gaussian, uniform or salt-and-pepper noise, for robustness and restoration pairs."
    params = (choice("kind", "Kind", ("gaussian", "uniform", "salt_and_pepper")), number("amount", "Amount", 0.05, 0.0, 1.0, 0.01),
              flag("monochrome", "Monochrome", False))

    def work(self, image, p, rng):
        values = np.asarray(image, dtype=np.float32) / 255.0
        source = np.random.default_rng(rng.randrange(2**32))
        shape = values.shape[:2] + ((1,) if p["monochrome"] else (3,))
        if p["kind"] == "gaussian":
            values = values + source.normal(0.0, p["amount"], shape)
        elif p["kind"] == "uniform":
            values = values + source.uniform(-p["amount"], p["amount"], shape)
        else:
            draw = source.random(values.shape[:2])
            values = np.where((draw < p["amount"] / 2)[..., None], 0.0, values)
            values = np.where((draw > 1 - p["amount"] / 2)[..., None], 1.0, values)
        return _picture(values)


@image_op
class Compression(_Filter):
    name, title = "image_compression", "Compression Artifacts"
    description = "Re-encodes as JPEG or WebP, for restoration and upscaling pairs."
    params = (choice("format", "Format", ("jpeg", "webp")), integer("quality", "Quality", 60, 1, 100),
              integer("jitter", "Random quality variation", 0, 0, 50))

    def work(self, image, p, rng):
        quality = min(100, max(1, p["quality"] + rng.randint(-p["jitter"], p["jitter"])))
        buffer = io.BytesIO()
        image.save(buffer, format=p["format"].upper(), quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


@image_op
class Denoise(_Filter):
    name, title = "image_denoise", "Denoise"
    description = "Median smoothing blended with the original."
    params = (integer("radius", "Radius (px)", 1, 1, 8), number("strength", "Strength", 1.0, 0.0, 1.0))

    def work(self, image, p, rng):
        return Image.blend(image, image.filter(ImageFilter.MedianFilter(p["radius"] * 2 + 1)), p["strength"])


@image_op
class Edges(_Filter):
    name, title = "image_edges", "Edge Detection"
    description = "Canny or Sobel edge maps, for control pairs."
    on_guides = False
    params = (choice("method", "Method", ("canny", "sobel")), number("sigma", "Smoothing", 1.4, 0.0, 8.0, 0.1),
              number("low", "Low threshold", 0.1, 0.0, 1.0, 0.01, visible_when={"method": ["canny"]}),
              number("high", "High threshold", 0.25, 0.0, 1.0, 0.01, visible_when={"method": ["canny"]}))

    def work(self, image, p, rng):
        from latentflow.transforms.edges import canny, sobel

        gray = np.asarray(image.convert("L"), dtype=np.float32).copy() / 255.0
        plane = torch.from_numpy(gray)[None, None]
        out = canny(plane, p["sigma"], p["low"], p["high"]) if p["method"] == "canny" else sobel(plane, p["sigma"])[0].clamp(0, 1)
        return _picture(np.repeat(out[0, 0].numpy()[..., None], 3, axis=2))


@image_op
class Morphology(_Filter):
    name, title = "image_morphology", "Dilate / Erode"
    description = "Grows or shrinks bright regions (useful on masks and edge maps)."
    params = (choice("operation", "Operation", ("dilate", "erode", "open", "close")), integer("radius", "Radius (px)", 2, 1, 32))

    def work(self, image, p, rng):
        size = p["radius"] * 2 + 1
        grow, shrink = ImageFilter.MaxFilter(size), ImageFilter.MinFilter(size)
        steps = {"dilate": (grow,), "erode": (shrink,), "open": (shrink, grow), "close": (grow, shrink)}[p["operation"]]
        for step in steps:
            image = image.filter(step)
        return image


@image_op
class DepthMap(_Filter):
    name, title = "image_depth", "Depth Map (ControlNet)"
    description = "Estimates a smooth structural depth map (foreground bright, background dark) for ControlNet / Guide training."
    on_guides = False
    params = (
        number("contrast", "Depth Contrast", 1.35, 0.4, 3.0, 0.05),
        number("smooth", "Smoothing", 2.0, 0.0, 8.0, 0.2),
        choice("invert", "Direction", ("near_white", "near_black")),
    )

    def work(self, image, p, rng):
        import torch.nn.functional as F

        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        sat = rgb.max(axis=2) - rgb.min(axis=2)
        t = torch.from_numpy(gray)[None, None]
        # Multi-scale local structure + vertical perspective prior (lower = closer) + saturation focus cue
        blur_s = F.avg_pool2d(F.pad(t, (2, 2, 2, 2), mode="reflect"), 5, stride=1)
        blur_l = F.avg_pool2d(F.pad(t, (8, 8, 8, 8), mode="reflect"), 17, stride=1)
        detail = (t - blur_l).abs()
        focus = F.avg_pool2d(F.pad(detail, (6, 6, 6, 6), mode="reflect"), 13, stride=1)
        h, w = gray.shape
        y_prior = torch.linspace(0.2, 0.85, h, dtype=torch.float32).view(1, 1, h, 1).expand(1, 1, h, w)
        sat_t = torch.from_numpy(sat)[None, None]
        raw = 0.42 * blur_s + 0.30 * (focus * 4.0).clamp(0, 1) + 0.18 * y_prior + 0.10 * sat_t
        if float(p["smooth"]) > 0.1:
            k = max(3, int(round(float(p["smooth"]) * 2)) | 1)
            pad = k // 2
            raw = F.avg_pool2d(F.pad(raw, (pad, pad, pad, pad), mode="reflect"), k, stride=1)
        lo, hi = float(raw.min()), float(raw.max())
        norm = ((raw - lo) / max(1e-5, hi - lo)).clamp(0, 1)
        norm = ((norm - 0.5) * float(p["contrast"]) + 0.5).clamp(0, 1)
        if p["invert"] == "near_black":
            norm = 1.0 - norm
        return _picture(np.repeat(norm[0, 0].numpy()[..., None], 3, axis=2))


@image_op
class NormalMap(_Filter):
    name, title = "image_normal", "Normal Map (ControlNet)"
    description = "Generates tangent-space RGB surface normals (Nx, Ny, Nz) from image/depth gradients for ControlNet geometry conditioning."
    on_guides = False
    params = (
        number("strength", "Normal Strength", 2.5, 0.2, 10.0, 0.1),
        number("smooth", "Pre-Smoothing", 1.2, 0.0, 6.0, 0.1),
    )

    def work(self, image, p, rng):
        from latentflow.transforms.edges import sobel

        gray = np.asarray(image.convert("L"), dtype=np.float32).copy() / 255.0
        plane = torch.from_numpy(gray)[None, None]
        _mag, gx, gy = sobel(plane, float(p["smooth"]))
        s = float(p["strength"])
        nx = -gx * s
        ny = -gy * s
        nz = torch.ones_like(nx)
        inv = torch.rsqrt(nx * nx + ny * ny + nz * nz + 1e-6)
        rgb = torch.cat([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], dim=1)
        arr = rgb[0].permute(1, 2, 0).clamp(0, 1).numpy()
        return _picture(arr)


@image_op
class Lineart(_Filter):
    name, title = "image_lineart", "Lineart / Soft Edge (ControlNet)"
    description = "Extracts clean ink-like lineart or soft HED-style contours via Difference-of-Gaussians for ControlNet training."
    on_guides = False
    params = (
        choice("style", "Style", ("lineart_white_on_black", "lineart_black_on_white", "soft_edge")),
        number("detail", "Line Detail", 1.5, 0.3, 4.0, 0.1),
        number("threshold", "Contrast", 1.8, 0.5, 5.0, 0.1),
    )

    def work(self, image, p, rng):
        import torch.nn.functional as F

        gray = np.asarray(image.convert("L"), dtype=np.float32).copy() / 255.0
        t = torch.from_numpy(gray)[None, None]
        k1 = max(3, int(round(float(p["detail"]) * 2)) | 1)
        k2 = k1 + 4
        b1 = F.avg_pool2d(F.pad(t, (k1 // 2,) * 4, mode="reflect"), k1, stride=1)
        b2 = F.avg_pool2d(F.pad(t, (k2 // 2,) * 4, mode="reflect"), k2, stride=1)
        dog = (b2 - b1).clamp(min=0.0) if p["style"] != "soft_edge" else (b2 - b1).abs()
        out = (dog * float(p["threshold"]) * 6.0).clamp(0.0, 1.0)
        if p["style"] == "lineart_black_on_white":
            out = 1.0 - out
        return _picture(np.repeat(out[0, 0].numpy()[..., None], 3, axis=2))
