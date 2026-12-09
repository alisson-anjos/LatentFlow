"""Referring-segmentation records and image stores (RefCOCO-family tables, COCO images).

Records come from the RefCOCO family annotation tables (``jxu124/refcoco``, ``jxu124/refcocoplus``,
``jxu124/refcocog``: polygons, boxes and sentences per referred object, with ``train`` /
``validation`` / ``test`` / ``testA`` / ``testB`` splits). Images are COCO train2014 pictures, read
straight from ``train2014.zip`` or from an extracted folder, so nothing needs to be unpacked.

Training uses only the ``train`` split; evaluation uses the held-out splits, so the reported
numbers are never computed on images whose referring expressions were trained on.
"""

from __future__ import annotations

import ast
import io
import json
import random
import threading
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

REFCOCO_SOURCES = ("refcoco", "refcocoplus", "refcocog")
EVAL_SPLITS = {
    "refcoco": ("validation", "testA", "testB"),
    "refcocoplus": ("validation", "testA", "testB"),
    "refcocog": ("validation", "test"),
}


@dataclass
class ReferringRecord:
    source: str
    split: str
    image_file: str  # COCO file name, e.g. COCO_train2014_000000581857.jpg
    width: int
    height: int
    polygons: list[list[float]]  # pixel coordinates, COCO polygon format
    sentences: list[str]
    category_id: int = 0
    ref_id: str = ""
    translations: dict[str, str] = field(default_factory=dict)


def _parse(value):
    if isinstance(value, (list, dict)):
        return value
    text = str(value)
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return ast.literal_eval(text)


def _split_files(folder: Path, split: str) -> list[Path]:
    return sorted(folder.glob(f"data/{split}-*.parquet")) or sorted(folder.glob(f"{split}-*.parquet"))


def load_refcoco_records(
    annotations_root: str | Path,
    sources: Iterable[str] = REFCOCO_SOURCES,
    splits: Iterable[str] = ("train",),
    max_records: int = 0,
) -> list[ReferringRecord]:
    """Read RefCOCO-family parquet tables from ``annotations_root/<source>/data/<split>-*.parquet``."""
    import pyarrow.parquet as pq

    root = Path(annotations_root)
    out: list[ReferringRecord] = []
    for source in sources:
        for split in splits:
            for path in _split_files(root / source, split):
                for row in pq.read_table(path).to_pylist():
                    ann = _parse(row["raw_anns"])
                    seg = ann.get("segmentation")
                    if not isinstance(seg, list) or not seg:
                        continue  # crowd RLE annotations are skipped
                    info = _parse(row["raw_image_info"])
                    sents = [s.get("sent") or s.get("raw") for s in _parse(row["sentences"])]
                    sents = [s for s in sents if s]
                    if not sents:
                        continue
                    out.append(
                        ReferringRecord(
                            source=source,
                            split=split,
                            image_file=str(info["file_name"]),
                            width=int(info["width"]),
                            height=int(info["height"]),
                            polygons=[list(map(float, p)) for p in seg if len(p) >= 6],
                            sentences=sents,
                            category_id=int(row.get("category_id") or 0),
                            ref_id=str(row.get("ref_id") or ""),
                        )
                    )
                    if max_records and len(out) >= max_records:
                        return out
    return out


def rasterize(polygons: list[list[float]], width: int, height: int, out_w: int, out_h: int) -> np.ndarray:
    """Polygons in ``width x height`` pixel space -> a boolean ``[out_h, out_w]`` mask (aspect may change)."""
    canvas = Image.new("L", (out_w, out_h), 0)
    draw = ImageDraw.Draw(canvas)
    sx, sy = out_w / float(width), out_h / float(height)
    for poly in polygons:
        pts = [(poly[i] * sx, poly[i + 1] * sy) for i in range(0, len(poly) - 1, 2)]
        if len(pts) >= 3:
            draw.polygon(pts, fill=1)
    return np.asarray(canvas, dtype=bool)


class CocoImageStore:
    """COCO train2014 images from the official zip (read in place) or an extracted folder."""

    def __init__(self, source: str | Path):
        self.source = Path(source)
        self._lock = threading.Lock()
        self._zip: zipfile.ZipFile | None = None
        self._names: dict[str, str] = {}
        if self.source.is_file() and self.source.suffix == ".zip":
            self._zip = zipfile.ZipFile(self.source)
            self._names = {Path(n).name: n for n in self._zip.namelist() if n.endswith(".jpg")}
        elif not self.source.is_dir():
            raise FileNotFoundError(f"COCO images not found: {self.source}")

    def __contains__(self, file_name: str) -> bool:
        if self._zip is not None:
            return file_name in self._names
        return (self.source / file_name).is_file()

    def open(self, file_name: str) -> Image.Image:
        if self._zip is not None:
            with self._lock:
                data = self._zip.read(self._names[file_name])
            return Image.open(io.BytesIO(data)).convert("RGB")
        return Image.open(self.source / file_name).convert("RGB")


def split_holdout(records: list[ReferringRecord], n: int, seed: int = 0) -> list[ReferringRecord]:
    """A fixed random subset, for quick periodic validation during training."""
    rng = random.Random(seed)
    idx = list(range(len(records)))
    rng.shuffle(idx)
    return [records[i] for i in idx[: max(0, n)]]
