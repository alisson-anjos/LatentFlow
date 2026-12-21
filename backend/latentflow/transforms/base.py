"""What an image operation is. Operations are applied lazily, when an item is rendered, so a dataset is never
copied just because a node was added to the graph."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from PIL import Image

from latentflow.core.types import ParamSpec


class ImageOp:
    """Subclass, fill in the class attributes and ``apply``, and decorate with ``image_op``."""

    name: str  # node type
    title: str
    description: str
    family: str  # palette group, e.g. "Image · Dimension"
    icon: str = "image"
    accent: str = "#38bdf8"
    params: Sequence[ParamSpec] = ()
    #: whether reference pictures of an edit pair get the same operation (they must for anything geometric)
    on_guides: bool = True
    #: True when parameters depend on the picture's content and are worked out once, on the target
    needs_prepare: bool = False

    def prepare(self, image: Image.Image, params: dict[str, Any]) -> dict[str, Any]:
        return params

    def apply(self, image: Image.Image, params: dict[str, Any], rng: random.Random) -> Image.Image:
        raise NotImplementedError

    def size(self, width: int, height: int, params: dict[str, Any]) -> tuple[int, int]:
        """Resulting size; operations that change dimensions override this."""
        return width, height


OPERATIONS: dict[str, ImageOp] = {}


def image_op(cls: type[ImageOp]) -> type[ImageOp]:
    if cls.name in OPERATIONS:
        raise ValueError(f"Image operation '{cls.name}' is registered twice.")
    OPERATIONS[cls.name] = cls()
    return cls


@dataclass(frozen=True)
class AppliedOp:
    """One operation with its settings, as carried by a dataset item."""

    name: str
    params: tuple[tuple[str, Any], ...]
    guides: bool = True  # whether an edit pair's reference pictures get it too

    @classmethod
    def of(cls, name: str, params: dict[str, Any], guides: bool = True) -> "AppliedOp":
        return cls(name, tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in params.items())), guides)

    @property
    def operation(self) -> ImageOp:
        return OPERATIONS[self.name]

    def values(self) -> dict[str, Any]:
        defaults = {p.name: p.default for p in self.operation.params}
        return {**defaults, **dict(self.params)}


def apply_ops(image: Image.Image, ops: Iterable[AppliedOp], seed: int = 0, *, frame: int = 0, time: float = 0, guides: bool = False) -> Image.Image:
    for index, applied in enumerate(ops):
        # the same seed for target and guides, so random operations make the same draw for a pair
        if guides and not applied.guides:
            continue
        draw = seed * 1009 + index
        if applied.name == "image_add_noise":
            draw += frame * 1_000_003
        values = applied.values()
        if timeline := values.get("timeline"):
            position = round((time - values["origin"]) * values["rate"])
            values["box"] = timeline[max(0, min(len(timeline)-1, position))]
        image = applied.operation.apply(image, values, random.Random(draw))
    return image


def output_size(width: int, height: int, ops: Iterable[AppliedOp]) -> tuple[int, int]:
    for applied in ops:
        width, height = applied.operation.size(width, height, applied.values())
    return width, height


# --- parameter shorthands used by the operation modules ---------------------------

def number(name: str, label: str, default: float, low: float, high: float, step: float = 0.05, **extra: Any) -> ParamSpec:
    return ParamSpec(name=name, label=label, kind="number", default=default, min=low, max=high, step=step, **extra)


def integer(name: str, label: str, default: int, low: int, high: int, step: int = 1, **extra: Any) -> ParamSpec:
    return ParamSpec(name=name, label=label, kind="integer", default=default, min=low, max=high, step=step, **extra)


def choice(name: str, label: str, options: Sequence[str], default: str | None = None, **extra: Any) -> ParamSpec:
    return ParamSpec(name=name, label=label, kind="select", default=default or options[0], options=list(options), **extra)


def flag(name: str, label: str, default: bool = False, **extra: Any) -> ParamSpec:
    return ParamSpec(name=name, label=label, kind="boolean", default=default, **extra)


def text(name: str, label: str, default: str = "", **extra: Any) -> ParamSpec:
    return ParamSpec(name=name, label=label, kind="string", default=default, **extra)


# --- pixel helpers ----------------------------------------------------------------

def keep_alpha(image: Image.Image, work) -> Image.Image:
    """Run ``work`` on the colour channels and put the alpha channel back."""
    if image.mode != "RGBA":
        return work(image.convert("RGB"))
    alpha = image.getchannel("A")
    out = work(image.convert("RGB")).convert("RGBA")
    out.putalpha(alpha.resize(out.size) if alpha.size != out.size else alpha)
    return out


def parse_colour(value: str) -> tuple[int, int, int]:
    from PIL import ImageColor

    try:
        return ImageColor.getrgb(str(value).strip() or "#000000")[:3]
    except ValueError as exc:
        raise RuntimeError(f"'{value}' is not a colour (use for example #ff8800 or 'white').") from exc
