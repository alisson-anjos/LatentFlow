"""Drawing on top of a picture or combining it with another one."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

from latentflow.transforms.base import ImageOp, choice, flag, image_op, integer, number, parse_colour, text

_MODES = {"normal": None, "multiply": ImageChops.multiply, "screen": ImageChops.screen, "add": ImageChops.add,
          "subtract": ImageChops.subtract, "difference": ImageChops.difference, "darken": ImageChops.darker,
          "lighten": ImageChops.lighter}


class _Compose(ImageOp):
    family = "Image · Compose"
    icon = "combine"
    accent = "#f472b6"
    on_guides = False


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


@image_op
class TextOverlay(_Compose):
    name, title = "image_add_text", "Add Text"
    description = "Writes a line of text on each picture, or on a strip added below it."
    params = (text("text", "Text", "sample"), integer("size", "Font size", 32, 6, 400),
              choice("place", "Placement", ("bottom_strip", "top_left", "bottom_left", "center")),
              text("colour", "Text colour", "#ffffff"), text("strip_colour", "Strip colour", "#000000",
                                                              visible_when={"place": ["bottom_strip"]}))

    def size(self, width, height, p):
        return (width, height + int(p["size"] * 1.6)) if p["place"] == "bottom_strip" else (width, height)

    def apply(self, image, p, rng):
        w, h = self.size(image.width, image.height, p)
        canvas = Image.new("RGB", (w, h), parse_colour(p["strip_colour"]))
        canvas.paste(image.convert("RGB"), (0, 0))
        draw = ImageDraw.Draw(canvas)
        font = _font(int(p["size"]))
        left, top, right, bottom = draw.textbbox((0, 0), p["text"], font=font)
        places = {"bottom_strip": ((w - right) // 2, image.height + int(p["size"] * 0.2)), "top_left": (12, 12),
                  "bottom_left": (12, h - bottom - 12), "center": ((w - right) // 2, (h - bottom) // 2)}
        draw.text(places[p["place"]], p["text"], fill=parse_colour(p["colour"]), font=font)
        return canvas


@image_op
class OverlayImage(_Compose):
    name, title = "image_overlay", "Overlay Image"
    description = "Blends a second picture (logo, texture, frame) over every picture."
    params = (text("path", "Overlay image path", ""), choice("blend", "Blend mode", tuple(_MODES)),
              number("opacity", "Opacity", 1.0, 0.0, 1.0), number("scale", "Size (fraction of width)", 1.0, 0.01, 1.0, 0.01),
              choice("anchor", "Anchor", ("center", "top_left", "top_right", "bottom_left", "bottom_right")),
              flag("tile", "Tile over the whole picture", False))
    needs_prepare = True

    def prepare(self, image, p):
        path = Path(str(p["path"])).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[3] / path
        if not str(p["path"]).strip() or not path.is_file():
            raise RuntimeError(f"Overlay Image: file not found: '{p['path']}'.")
        return {**p, "file": str(path)}

    def apply(self, image, p, rng):
        with Image.open(p["file"]) as source:
            layer = source.convert("RGBA")
        width = max(1, round(image.width * p["scale"]))
        layer = layer.resize((width, max(1, round(layer.height * width / layer.width))), Image.Resampling.LANCZOS)
        sheet = Image.new("RGBA", image.size, (0, 0, 0, 0))
        if p["tile"]:
            for y in range(0, image.height, layer.height):
                for x in range(0, image.width, layer.width):
                    sheet.paste(layer, (x, y))
        else:
            ax, ay = {"center": (0.5, 0.5), "top_left": (0, 0), "top_right": (1, 0), "bottom_left": (0, 1), "bottom_right": (1, 1)}[p["anchor"]]
            sheet.paste(layer, (round((image.width - layer.width) * ax), round((image.height - layer.height) * ay)))
        base = image.convert("RGB")
        colour = sheet.convert("RGB")
        mixed = colour if _MODES[p["blend"]] is None else _MODES[p["blend"]](base, colour)
        mask = sheet.getchannel("A").point(lambda v: int(v * p["opacity"] + 0.5))
        out = Image.composite(mixed, base, mask)
        if image.mode == "RGBA":
            out = out.convert("RGBA")
            out.putalpha(image.getchannel("A"))
        return out
