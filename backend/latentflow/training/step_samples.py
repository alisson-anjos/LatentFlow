"""Which dataset files fed one training step (a step may use many: batch size x accumulation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from latentflow.engine.media import media_kind
from latentflow.training.telemetry import SampleInfo

#: references are small but are kept for every step, so the list still has an end
LIMIT = 1024
#: only the first files carry their caption; the rest are name, path and kind
CAPTIONED = 16


def step_samples(infos: Sequence[SampleInfo], used: Sequence[int]) -> list[dict[str, Any]]:
    """References only (no pixels), in the order used and without repeats."""
    out = []
    for position, index in enumerate(list(dict.fromkeys(used))[:LIMIT]):
        info = infos[index]
        entry: dict[str, Any] = {"name": info.name, "path": info.path, "kind": media_kind(Path(info.path))}
        if info.guide_paths:
            entry["references"] = [
                {"name": path.name, "path": str(path), "kind": media_kind(path), "folder": path.parent.name}
                for path in info.guide_paths
            ]
        if position < CAPTIONED:
            entry["caption"] = info.caption
        out.append(entry)
    return out
