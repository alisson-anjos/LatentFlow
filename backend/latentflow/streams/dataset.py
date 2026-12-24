"""Combining, balancing, splitting, ordering and pairing datasets."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

from latentflow.core.types import PortType
from latentflow.streams.base import Port, StreamNode, both, stream_node
from latentflow.transforms.base import choice, flag, integer, number


def materialise(item, folder: Path, index: int):
    """An item whose operations are baked into a file (needed when it stops being the target of a pair)."""
    if not item.ops:
        return item
    target = folder / f"{index:05d}_{item.path.stem}.png"
    item.render()[0].save(target)
    mask = item.mask
    if mask is not None and Path(mask) != Path(item.path):  # the mask is baked the same way (the alpha travels in the png)
        from latentflow.engine.masks import render_mask

        mask = folder / "masks" / target.name
        mask.parent.mkdir(parents=True, exist_ok=True)
        render_mask(item).save(mask)
    elif mask is not None:
        mask = target
    return replace(item, path=target, ops=(), augment=None, mask=mask)


@stream_node
class Merge(StreamNode):
    name, title = "dataset_merge", "Merge Datasets"
    description = "Joins up to four streams, optionally dropping repeated files."
    inputs = (Port("media", "Dataset A"), Port("b", "Dataset B"), Port("c", "Dataset C", required=False),
              Port("d", "Dataset D", required=False))
    params = (flag("unique", "Keep each file once", False),)

    def run(self, streams, p, ctx):
        items = [i for port in self.inputs for i in streams.get(port.id, [])]
        if p["unique"]:
            seen, kept = set(), []
            for item in items:
                key = (item.path.resolve(), item.ops)
                if key not in seen:
                    seen.add(key)
                    kept.append(item)
            items = kept
        return both(items), f"{len(items)} items from {sum(bool(streams.get(x.id)) for x in self.inputs)} streams"


@stream_node
class Repeat(StreamNode):
    name, title = "dataset_repeat", "Repeat / Balance"
    description = "Repeats a stream so a small concept weighs more after merging."
    params = (integer("times", "Times", 2, 1, 1000),)

    def run(self, streams, p, ctx):
        items = list(streams["media"]) * int(p["times"])
        return both(items), f"{len(streams['media'])} x {p['times']} = {len(items)}"


@stream_node
class Sample(StreamNode):
    name, title = "dataset_sample", "Sample / Shuffle"
    description = "Takes the first, a random choice or every n-th item, or shuffles the stream."
    params = (choice("mode", "Mode", ("shuffle", "random", "first", "every_nth")),
              integer("count", "Count", 100, 1, 1_000_000, visible_when={"mode": ["random", "first"]}),
              integer("step", "Every n-th", 2, 1, 10_000, visible_when={"mode": ["every_nth"]}),
              integer("seed", "Seed", 42, 0, 2**31 - 1, visible_when={"mode": ["shuffle", "random"]}))

    def run(self, streams, p, ctx):
        items = list(streams["media"])
        rng = random.Random(int(p["seed"]))
        if p["mode"] == "shuffle":
            rng.shuffle(items)
        elif p["mode"] == "random":
            items = rng.sample(items, min(int(p["count"]), len(items)))
        elif p["mode"] == "first":
            items = items[: int(p["count"])]
        else:
            items = items[:: int(p["step"])]
        return both(items), f"{p['mode']}: {len(items)} of {len(streams['media'])}"


@stream_node
class Split(StreamNode):
    name, title = "dataset_split", "Train / Validation Split"
    description = "Holds out source files for validation. Variations of the same file stay together."
    outputs = (Port("media", "Training"), Port("text", "Training Prompts", PortType.TEXT_BATCH, False),
               Port("validation", "Validation"))
    params = (number("validation", "Validation share", 0.1, 0.0, 0.9, 0.01), integer("seed", "Seed", 42, 0, 2**31 - 1))

    def run(self, streams, p, ctx):
        items = list(streams["media"])
        paths = [item.path.resolve() for item in items]
        sources = list(dict.fromkeys(paths))
        random.Random(int(p["seed"])).shuffle(sources)
        count = min(max(0, len(sources) - 1), round(len(sources) * float(p["validation"])))
        held = set(sources[:count])
        train = [item for item, path in zip(items, paths) if path not in held]
        validation = [item for item, path in zip(items, paths) if path in held]
        return {**both(train), "validation": validation}, f"training {len(train)} | validation {len(validation)}"


@stream_node
class Sort(StreamNode):
    name, title = "dataset_sort", "Sort"
    description = "Orders a stream by file name, caption length, picture size or VLM score."
    params = (choice("by", "Order by", ("name", "caption_length", "pixels", "score")), flag("descending", "Descending", False))

    def run(self, streams, p, ctx):
        from latentflow.engine.data_pipeline import item_size

        keys = {"name": lambda i: i.path.name, "caption_length": lambda i: len(i.caption.split()),
                "pixels": lambda i: item_size(i)[0] * item_size(i)[1], "score": lambda i: -1.0 if i.score is None else i.score}
        items = sorted(streams["media"], key=keys[p["by"]], reverse=bool(p["descending"]))
        return both(items), f"{len(items)} items by {p['by']}"


@stream_node
class PairBuilder(StreamNode):
    name, title = "dataset_pair", "Pair Builder (Target + Guide)"
    adds = "guide"
    description = "Builds edit / control pairs from a target stream and a guide stream, matched by file name or order."
    inputs = (Port("media", "Target"), Port("guide", "Guide", PortType.GUIDE_BATCH))
    outputs = (Port("media", "Paired Media"), Port("text", "Prompts", PortType.TEXT_BATCH, False),
               Port("guide", "Guide Media", PortType.GUIDE_BATCH, False))
    params = (choice("match", "Match by", ("name", "order")), flag("skip_unmatched", "Skip targets without a guide", False))

    def run(self, streams, p, ctx):
        targets, guides = streams["media"], streams["guide"]
        folder = ctx.folder(self.name, "|".join(f"{i.path}{i.ops}" for i in [*targets, *guides]))
        by_name = {g.path.stem: g for g in guides}
        out, missing = [], 0
        for index, target in enumerate(targets):
            guide = by_name.get(target.path.stem) if p["match"] == "name" else (guides[index] if index < len(guides) else None)
            if guide is None:
                if not p["skip_unmatched"]:
                    raise RuntimeError(f"Pair Builder: no guide for '{target.path.name}' (matching by {p['match']}).")
                missing += 1
                continue
            made = materialise(guide, folder / "guides", index) if _ready(folder / "guides") else guide
            wanted = materialise(target, folder / "targets", index) if _ready(folder / "targets") else target
            out.append(replace(wanted, guides=(*wanted.guides, made.path)))
        if not out:
            raise RuntimeError("Pair Builder: no pairs could be built.")
        return {"media": out, "text": out, "guide": out}, f"{len(out)} pairs" + (f" | {missing} without a guide" if missing else "")


def _ready(folder: Path) -> bool:
    folder.mkdir(parents=True, exist_ok=True)
    return True


@stream_node
class Statistics(StreamNode):
    name, title = "dataset_stats", "Dataset Report"
    description = "Counts files, sizes, aspect ratios, caption lengths and assigned buckets; the stream passes through."
    icon = "bar-chart"

    def run(self, streams, p, ctx):
        from latentflow.engine.data_pipeline import item_size

        items = streams["media"]
        sizes = [item_size(i) for i in items]
        aspects = Counter(f"{w / h:.2f}" for w, h in sizes)
        words = [len(i.caption.split()) for i in items]
        empty = sum(1 for n in words if not n)
        report = (f"{len(items)} items | width {min(w for w, _ in sizes)}-{max(w for w, _ in sizes)} | "
                  f"height {min(h for _, h in sizes)}-{max(h for _, h in sizes)} | "
                  f"common aspects {', '.join(f'{a} ({n})' for a, n in aspects.most_common(3))} | "
                  f"caption words avg {sum(words) / len(words):.1f}, empty {empty}")
        buckets = Counter((item.bucket, item.frames) for item in items if item.bucket is not None)
        if buckets:
            labels = []
            for ((width, height), frames), count in buckets.most_common(8):
                dimensions = f"{width}×{height}" + (f"×{frames}f" if frames else "")
                labels.append(f"{dimensions}: {count}")
            report += f" | {len(buckets)} buckets · {', '.join(labels)}"
            if len(buckets) > len(labels):
                report += f" · +{len(buckets) - len(labels)} more"
        return both(items), report
