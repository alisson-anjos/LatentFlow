"""Which dataset files fed one training step (a step may use many: batch size x accumulation)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from latentflow.engine.media import media_kind
from latentflow.training.telemetry import SampleInfo

#: references are small but are kept for every step, so the list still has an end
LIMIT = 1024
#: only the first files carry their caption; the rest are name, path and kind
CAPTIONED = 16


def step_samples(infos: Sequence[SampleInfo], used: Sequence[int]) -> list[dict[str, str]]:
    """References only (no pixels), in the order used and without repeats."""
    out = []
    for position, index in enumerate(list(dict.fromkeys(used))[:LIMIT]):
        info = infos[index]
        entry = {"name": info.name, "path": info.path, "kind": media_kind(Path(info.path))}
        if position < CAPTIONED:
            entry["caption"] = info.caption[:300]
        out.append(entry)
    return out
