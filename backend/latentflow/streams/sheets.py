"""Sprite sheets and side by side composition. These nodes create new files in the workspace cache."""

from __future__ import annotations

import math
from dataclasses import replace

from PIL import Image, ImageChops, ImageOps

from latentflow.core.types import PortType
from latentflow.streams.base import Port, StreamNode, both, stream_node
from latentflow.transforms.base import choice, integer, number, parse_colour, text


def _key(items, p) -> str:
    return "|".join(f"{i.path}{i.path.stat().st_mtime_ns}{i.ops}" for i in items) + str(sorted(p.items()))


def _made(source, path):
    """A new item for a file written by a node: operations are already in its pixels."""
    return replace(source, path=path, ops=(), augment=None, bucket=None)


@stream_node
class Split(StreamNode):
    name, title = "sheet_split", "Split Sprite Sheet"
    description = "Cuts every picture into a grid of tiles."
    icon = "grid"
    params = (integer("rows", "Rows", 2, 1, 64), integer("columns", "Columns", 2, 1, 64), integer("gap", "Gap (px)", 0, 0, 512))

    def run(self, streams, p, ctx):
        folder = ctx.folder(self.name, _key(streams["media"], p))
        rows, cols, gap = int(p["rows"]), int(p["columns"]), int(p["gap"])
        out = []
        for index, item in enumerate(streams["media"]):
            image = item.render()[0]
            width, height = (image.width - gap * (cols - 1)) // cols, (image.height - gap * (rows - 1)) // rows
            if width < 1 or height < 1:
                raise RuntimeError(f"Split Sprite Sheet: {item.path.name} is too small for {rows} x {cols} tiles.")
            for r in range(rows):
                for c in range(cols):
                    path = folder / f"{index:05d}_{item.path.stem}_{r}_{c}.png"
                    left, top = c * (width + gap), r * (height + gap)
                    image.crop((left, top, left + width, top + height)).save(path)
                    out.append(_made(item, path))
        return both(out), f"{len(streams['media'])} sheets -> {len(out)} tiles"


@stream_node
class Merge(StreamNode):
    name, title = "sheet_merge", "Build Contact Sheet"
    description = "Packs consecutive pictures into grids."
    icon = "grid"
    params = (integer("columns", "Columns", 2, 1, 32), integer("per_sheet", "Pictures per sheet", 4, 1, 256),
              integer("tile", "Tile size (px)", 512, 32, 4096, 32), integer("gap", "Gap (px)", 0, 0, 256),
              text("colour", "Background", "#000000"))

    def run(self, streams, p, ctx):
        folder = ctx.folder(self.name, _key(streams["media"], p))
        items, per, cols, tile, gap = streams["media"], int(p["per_sheet"]), int(p["columns"]), int(p["tile"]), int(p["gap"])
        out = []
        for number_, start in enumerate(range(0, len(items), per)):
            group = items[start : start + per]
            rows = math.ceil(len(group) / cols)
            sheet = Image.new("RGB", (cols * tile + gap * (cols - 1), rows * tile + gap * (rows - 1)), parse_colour(p["colour"]))
            for i, item in enumerate(group):
                picture = ImageOps.fit(item.render()[0].convert("RGB"), (tile, tile), Image.Resampling.LANCZOS)
                sheet.paste(picture, ((i % cols) * (tile + gap), (i // cols) * (tile + gap)))
            path = folder / f"sheet_{number_:05d}.png"
            sheet.save(path)
            out.append(_made(group[0], path))
        return both(out), f"{len(items)} pictures -> {len(out)} sheets"


@stream_node
class Combine(StreamNode):
    name, title = "images_combine", "Stack / Blend Two Streams"
    description = "Places pictures of two streams side by side, one above the other, or blends them (pairs by order)."
    category = "Image · Compose"
    icon = "combine"
    accent = "#f472b6"
    inputs = (Port("media", "Stream A"), Port("b", "Stream B"))
    params = (choice("mode", "Mode", ("side_by_side", "stacked", "blend", "difference", "multiply", "screen")),
              number("opacity", "Opacity of B", 0.5, 0.0, 1.0, visible_when={"mode": ["blend"]}),
              integer("gap", "Gap (px)", 0, 0, 256, visible_when={"mode": ["side_by_side", "stacked"]}),
              text("colour", "Gap colour", "#000000", visible_when={"mode": ["side_by_side", "stacked"]}))

    def run(self, streams, p, ctx):
        first, second = streams["media"], streams["b"]
        count = min(len(first), len(second))
        folder = ctx.folder(self.name, _key([*first[:count], *second[:count]], p))
        out = []
        for index in range(count):
            a, b = first[index].render()[0].convert("RGB"), second[index].render()[0].convert("RGB")
            mode = p["mode"]
            if mode in ("side_by_side", "stacked"):
                gap = int(p["gap"])
                if mode == "side_by_side":
                    b = b.resize((max(1, round(b.width * a.height / b.height)), a.height), Image.Resampling.LANCZOS)
                    result = Image.new("RGB", (a.width + gap + b.width, a.height), parse_colour(p["colour"]))
                    result.paste(a, (0, 0)), result.paste(b, (a.width + gap, 0))
                else:
                    b = b.resize((a.width, max(1, round(b.height * a.width / b.width))), Image.Resampling.LANCZOS)
                    result = Image.new("RGB", (a.width, a.height + gap + b.height), parse_colour(p["colour"]))
                    result.paste(a, (0, 0)), result.paste(b, (0, a.height + gap))
            else:
                b = ImageOps.fit(b, a.size, Image.Resampling.LANCZOS)
                operations = {"difference": ImageChops.difference, "multiply": ImageChops.multiply, "screen": ImageChops.screen}
                result = Image.blend(a, b, float(p["opacity"])) if mode == "blend" else operations[mode](a, b)
            path = folder / f"{index:05d}_{first[index].path.stem}.png"
            result.save(path)
            out.append(_made(first[index], path))
        if not out:
            raise RuntimeError("Stack / Blend: both streams need pictures.")
        extra = abs(len(first) - len(second))
        return both(out), f"{len(out)} pictures" + (f" | {extra} without a partner" if extra else "")
