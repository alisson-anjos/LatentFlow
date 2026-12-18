"""The exact module structure of any checkpoint, read from its header (zero VRAM, no model code).

Every tensor name ``a.b.c.weight`` belongs to the module ``a.b.c``; the tree of those modules, their parameter
shapes and counts is exactly what the file holds. The kind of each layer (linear, convolution, norm, embedding…) is
read from its parameter names and shapes and is labeled as such. Siblings with numeric names and identical structure
(``blocks.0`` … ``blocks.23``) are folded into one entry with ``repeat``, so a deep model stays readable.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

MAX_NODES = 4000  # entries sent to the interface; deeper trees are cut and marked "truncated"


def _layer_kind(name: str, params: dict[str, tuple[int, ...]]) -> str:
    """What a leaf module is, from its own parameter names and shapes."""
    low = name.lower().rsplit(".", 1)[-1]
    weight = params.get("weight")
    if weight is None:
        if {"gamma", "beta"} <= params.keys() and "grn" in low:
            return "global_response_norm"
        scale = params.get("scale")
        if scale is not None and len(scale) == 1 and len(params) == 1 and "norm" in low:
            return "rms_norm"
        return "parameters"
    rank = len(weight)
    if rank == 1:
        if any(t in low for t in ("bn", "batch")) or "running_mean" in params:
            return "batch_norm"
        if any(t in low for t in ("group", "gn")):
            return "group_norm"
        if "bias" not in params and any(t in low for t in ("rms", "norm", "ln")):
            return "rms_norm"
        return "layer_norm" if any(t in low for t in ("norm", "ln")) or "bias" in params else "scale"
    if rank == 2:
        if any(t in low for t in ("embed", "wte", "wpe", "tok", "vocab")) and "bias" not in params:
            return "embedding"
        return "linear"
    if rank in (3, 4, 5):
        dims = {3: "1d", 4: "2d", 5: "3d"}[rank]
        return f"depthwise_conv{dims}" if weight[1] == 1 and weight[0] > 1 else f"conv{dims}"
    return "parameters"


def _numel(shape: tuple[int, ...]) -> int:
    return math.prod(shape) if shape else 1


def build_tree(shapes: dict[str, tuple[int, ...]], dtypes: dict[str, str] | None = None) -> dict[str, Any]:
    root: dict[str, Any] = {"name": "", "children": {}, "params": {}}
    for key, shape in shapes.items():
        parts = key.split(".")
        node = root
        for part in parts[:-1]:
            node = node["children"].setdefault(part, {"name": part, "children": {}, "params": {}})
        node["params"][parts[-1]] = tuple(int(d) for d in shape)

    def finish(node: dict[str, Any], path: str) -> dict[str, Any]:
        # numbered children in numeric order (headers list them as text: 0, 1, 10, 11, …, 2)
        ordered = sorted(node["children"].items(), key=lambda item: (0, int(item[0])) if item[0].isdigit() else (1, 0))
        children = [finish(child, f"{path}.{name}" if path else name) for name, child in ordered]
        own = sum(_numel(s) for s in node["params"].values())
        out: dict[str, Any] = {
            "name": node["name"] or "(model)",
            "path": path,
            "params": own + sum(c["params"] * c.get("repeat", 1) for c in children),
        }
        if node["params"]:
            out["tensors"] = {k: list(v) for k, v in node["params"].items()}
            if not children:
                out["kind"] = _layer_kind(path, node["params"])
        if children:
            out["children"] = _fold_repeats(children)
        out["signature"] = _signature(out)
        return out

    tree = finish(root, "")
    _strip_signatures(tree)
    return tree


def _signature(node: dict[str, Any]) -> str:
    inner = ",".join(f"{c['name'] if not c['name'].isdigit() else '#'}:{c['signature']}x{c.get('repeat', 1)}"
                     for c in node.get("children", []))
    own = ",".join(f"{k}{v}" for k, v in sorted(node.get("tensors", {}).items()))
    return f"{node.get('kind', '')}[{own}]({inner})"


def _fold_repeats(children: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Consecutive numeric siblings with the same structure become one entry with ``repeat`` and ``indices``."""
    folded: list[dict[str, Any]] = []
    for child in children:
        last = folded[-1] if folded else None
        if (last is not None and child["name"].isdigit() and last["name"].split("–")[0].isdigit()
                and last["signature"] == child["signature"] and "repeat_of" not in child):
            last["repeat"] = last.get("repeat", 1) + 1
            first = last["name"].split("–")[0]
            last["name"] = f"{first}–{child['name']}"
            continue
        folded.append(dict(child))
    return folded


def _strip_signatures(node: dict[str, Any]) -> None:
    node.pop("signature", None)
    for child in node.get("children", []):
        _strip_signatures(child)


def _count(node: dict[str, Any]) -> int:
    return 1 + sum(_count(c) for c in node.get("children", []))


def _cut(node: dict[str, Any], budget: list[int]) -> None:
    budget[0] -= 1
    kept = []
    for child in node.get("children", []):
        if budget[0] <= 0:
            node["truncated"] = True
            break
        kept.append(child)
        _cut(child, budget)
    if "children" in node:
        node["children"] = kept


def read_shapes(path: str | Path) -> tuple[dict[str, tuple[int, ...]], dict[str, str], dict[str, str]]:
    from safetensors import safe_open

    shapes: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str, str] = {}
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        metadata = dict(sf.metadata() or {})
        for key in sf.keys():
            piece = sf.get_slice(key)
            shapes[key] = tuple(piece.get_shape())
            dtypes[key] = str(piece.get_dtype())
    return shapes, dtypes, metadata


def checkpoint_structure(path: str | Path) -> dict[str, Any]:
    """The exact module tree of a checkpoint, with layer-kind and dtype totals."""
    shapes, dtypes, _ = read_shapes(path)
    tree = build_tree(shapes, dtypes)
    kinds: Counter[str] = Counter()

    def tally(node: dict[str, Any], times: int) -> None:
        times *= node.get("repeat", 1)
        if "kind" in node:
            kinds[node["kind"]] += times
        for child in node.get("children", []):
            tally(child, times)

    tally(tree, 1)
    total = _count(tree)
    if total > MAX_NODES:
        _cut(tree, [MAX_NODES])
    return {
        "tree": tree,
        "total_params": sum(_numel(s) for s in shapes.values()),
        "tensors": len(shapes),
        "layer_kinds": dict(kinds.most_common()),
        "dtypes": dict(Counter(dtypes.values()).most_common()),
        "modules": total,
        "truncated": total > MAX_NODES,
    }
