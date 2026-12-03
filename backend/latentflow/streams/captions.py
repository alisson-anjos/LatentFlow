"""Editing and filtering captions. Files on disk are not touched; use Save to Disk to keep the result."""

from __future__ import annotations

import random
import re
from dataclasses import replace

from latentflow.core.types import PortType
from latentflow.streams.base import Port, StreamNode, both, stream_node
from latentflow.transforms.base import choice, flag, integer, number, text


class _Captions(StreamNode):
    category = "Captions"
    icon = "type"
    accent = "#facc15"

    def edit(self, caption: str, item, index: int, p: dict) -> str:
        raise NotImplementedError

    def run(self, streams, p, ctx):
        items = [replace(item, caption=self.edit(item.caption, item, index, p)) for index, item in enumerate(streams["media"])]
        changed = sum(a.caption != b.caption for a, b in zip(items, streams["media"]))
        sample = items[0].caption[:120] if items else ""
        return both(items), f"{changed} of {len(items)} changed | {sample}"


@stream_node
class Affix(_Captions):
    name, title = "caption_affix", "Trigger Word / Prefix / Suffix"
    description = "Adds a trigger word, prefix or suffix, without repeating what is already there."
    params = (text("prefix", "Prefix / trigger", "", placeholder="ohwx person"), text("suffix", "Suffix", ""),
              text("separator", "Separator", ", "))

    def edit(self, caption, item, index, p):
        parts = [caption.strip()] if caption.strip() else []
        if p["prefix"] and p["prefix"].lower() not in caption.lower():
            parts.insert(0, p["prefix"])
        if p["suffix"] and p["suffix"].lower() not in caption.lower():
            parts.append(p["suffix"])
        return str(p["separator"]).join(parts)


@stream_node
class Replace(_Captions):
    name, title = "caption_replace", "Find & Replace"
    description = "Plain or regular expression replacement in every caption."
    params = (text("find", "Find", ""), text("replacement", "Replace with", ""), flag("regex", "Regular expression", False),
              flag("ignore_case", "Ignore case", True))

    def edit(self, caption, item, index, p):
        if not p["find"]:
            return caption
        pattern = p["find"] if p["regex"] else re.escape(p["find"])
        replacement = p["replacement"] if p["regex"] else p["replacement"].replace("\\", "\\\\")
        try:
            return re.sub(pattern, replacement, caption, flags=re.IGNORECASE if p["ignore_case"] else 0)
        except re.error as exc:
            raise RuntimeError(f"Find & Replace: invalid regular expression: {exc}") from exc


@stream_node
class Template(_Captions):
    name, title = "caption_template", "Caption Template"
    description = "Builds captions from a pattern with {caption}, {filename}, {folder}, {index} and {score}."
    params = (text("template", "Template", "a photo of ohwx, {caption}"),)

    def edit(self, caption, item, index, p):
        values = {"caption": caption, "filename": item.path.stem.replace("_", " "), "folder": item.path.parent.name,
                  "index": index + 1, "score": "" if item.score is None else f"{item.score:g}"}
        try:
            return str(p["template"]).format(**values).strip()
        except (KeyError, IndexError, ValueError) as exc:
            raise RuntimeError(f"Caption Template: unknown placeholder or bad braces ({exc}).") from exc


@stream_node
class Clean(_Captions):
    name, title = "caption_clean", "Clean Up Captions"
    description = "Removes boilerplate phrases, quotes and repeated spaces, and limits the length."
    params = (text("remove", "Phrases to remove (| separated)", "The image shows|This image depicts|In this image,"),
              flag("lowercase", "Lowercase", False), flag("strip_quotes", "Strip surrounding quotes", True),
              flag("single_line", "Join lines", True), integer("max_words", "Max words (0 = no limit)", 0, 0, 2000))

    def edit(self, caption, item, index, p):
        for phrase in filter(None, (x.strip() for x in str(p["remove"]).split("|"))):
            caption = re.sub(re.escape(phrase), "", caption, flags=re.IGNORECASE)
        if p["single_line"]:
            caption = " ".join(caption.split())
        caption = caption.strip(" ,;")
        if p["strip_quotes"]:
            caption = caption.strip("\"'“”‘’ ")
        if p["max_words"]:
            caption = " ".join(caption.split()[: int(p["max_words"])])
        return caption.lower() if p["lowercase"] else caption


@stream_node
class Shuffle(_Captions):
    name, title = "caption_shuffle", "Shuffle / Drop Tags"
    description = "For tag captions: shuffles tags, keeps the first ones in place and drops some at random."
    params = (text("separator", "Tag separator", ","), integer("keep_first", "Keep first tags in place", 1, 0, 100),
              number("drop", "Drop probability", 0.0, 0.0, 1.0), integer("seed", "Seed", 42, 0, 2**31 - 1))

    def edit(self, caption, item, index, p):
        separator = str(p["separator"]) or ","
        tags = [t.strip() for t in caption.split(separator) if t.strip()]
        rng = random.Random(int(p["seed"]) * 100003 + index)
        head, tail = tags[: p["keep_first"]], tags[p["keep_first"]:]
        rng.shuffle(tail)
        return f"{separator} ".join(head + [t for t in tail if rng.random() >= p["drop"]])


@stream_node
class Filter(_Captions):
    name, title = "caption_filter", "Filter by Caption"
    description = "Keeps or removes items by words in their caption or by caption length."
    params = (text("contains", "Words (| separated)", ""), choice("action", "Items containing them", ("keep", "remove")),
              integer("min_words", "Min words", 0, 0, 1000))

    def run(self, streams, p, ctx):
        words = [w.strip().lower() for w in str(p["contains"]).split("|") if w.strip()]
        kept = []
        for item in streams["media"]:
            hit = any(w in item.caption.lower() for w in words)
            if (not words or hit == (p["action"] == "keep")) and len(item.caption.split()) >= p["min_words"]:
                kept.append(item)
        if not kept:
            raise RuntimeError("Filter by Caption: nothing is left.")
        return both(kept), f"kept {len(kept)} of {len(streams['media'])}"


@stream_node
class Combine(_Captions):
    name, title = "caption_combine", "Combine Captions"
    description = "Joins the captions of two streams, matched by file name or order (e.g. tags + VLM description)."
    inputs = (Port("media", "Media Stream"), Port("other", "Other Captions", PortType.TEXT_BATCH))
    params = (choice("match", "Match by", ("name", "order")), text("separator", "Separator", ". "))

    def run(self, streams, p, ctx):
        others = streams["other"]
        by_name = {o.path.stem: o.caption for o in others}
        out = []
        for index, item in enumerate(streams["media"]):
            extra = by_name.get(item.path.stem, "") if p["match"] == "name" else (others[index].caption if index < len(others) else "")
            out.append(replace(item, caption=str(p["separator"]).join(x for x in (item.caption, extra) if x)))
        return both(out), f"{len(out)} captions | {out[0].caption[:100] if out else ''}"
