"""Creating pictures from nothing: plain colours, gradients, noise, checkerboards and text cards."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from latentflow.streams.base import StreamNode, both, stream_node
from latentflow.transforms.base import choice, integer, parse_colour, text


@stream_node
class Create(StreamNode):
    name, title = "create_image", "Create Images"
    description = "Generates synthetic pictures (backgrounds, control inputs, regularisation or test data)."
    icon = "square-plus"
    inputs = ()
    params = (choice("kind", "Kind", ("colour", "gradient", "noise", "checkerboard", "text")),
              integer("width", "Width", 1024, 8, 8192, 8), integer("height", "Height", 1024, 8, 8192, 8),
              integer("count", "How many", 1, 1, 10_000), text("colour_a", "Colour A", "#202020"),
              text("colour_b", "Colour B", "#d0d0d0"), integer("cell", "Cell size (px)", 64, 1, 4096, visible_when={"kind": ["checkerboard"]}),
              text("words", "Text", "LatentFlow", visible_when={"kind": ["text"]}), integer("seed", "Seed", 42, 0, 2**31 - 1),
              text("caption", "Caption", ""))

    def picture(self, p: dict, index: int) -> Image.Image:
        width, height, kind = int(p["width"]), int(p["height"]), p["kind"]
        a, b = parse_colour(p["colour_a"]), parse_colour(p["colour_b"])
        if kind == "colour":
            return Image.new("RGB", (width, height), a)
        if kind == "gradient":
            ramp = Image.linear_gradient("L").rotate(90 * (index % 4)).resize((width, height))
            return ImageOps.colorize(ramp, black=a, white=b)
        if kind == "noise":
            values = np.random.default_rng(int(p["seed"]) + index).integers(0, 256, (height, width, 3), dtype=np.uint8)
            return Image.fromarray(values, "RGB")
        if kind == "checkerboard":
            y, x = np.mgrid[0:height, 0:width]
            board = (((x // p["cell"]) + (y // p["cell"])) % 2).astype(bool)
            return Image.fromarray(np.where(board[..., None], np.asarray(b), np.asarray(a)).astype(np.uint8), "RGB")
        from latentflow.transforms.compose import _font

        image = Image.new("RGB", (width, height), a)
        draw = ImageDraw.Draw(image)
        font = _font(max(8, height // 8))
        _, _, right, bottom = draw.textbbox((0, 0), p["words"], font=font)
        draw.text(((width - right) // 2, (height - bottom) // 2), p["words"], fill=b, font=font)
        return image

    def run(self, streams, p, ctx):
        from latentflow.engine.data_pipeline import Item

        folder = ctx.folder(self.name, str(sorted(p.items())))
        out = []
        for index in range(int(p["count"])):
            path = folder / f"{p['kind']}_{index:05d}.png"
            if not path.exists():
                self.picture(p, index).save(path)
            out.append(Item(path=path, caption=str(p["caption"])))
        return both(out), f"{len(out)} {p['kind']} pictures {p['width']}x{p['height']}"
