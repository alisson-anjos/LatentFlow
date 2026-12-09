"""Referring-segmentation metrics accumulated over a split.

- ``cIoU``: cumulative intersection over cumulative union (the RefCOCO standard),
- ``mIoU``: mean per-sample IoU,
- ``prec@0.5``: share of samples with IoU >= 0.5,
- ``no_target_acc``: share of absent-referent samples predicted empty (gRefCOCO's N-acc),
- ``ms``: mean latency per sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SegMetrics:
    inter: float = 0.0
    union: float = 0.0
    ious: list[float] = field(default_factory=list)
    no_target_hits: int = 0
    no_target_total: int = 0
    times_ms: list[float] = field(default_factory=list)

    def add(self, pred: np.ndarray, target: np.ndarray | None, ms: float = 0.0) -> float:
        self.times_ms.append(float(ms))
        pred = pred.astype(bool)
        if target is None or not target.any():
            self.no_target_total += 1
            self.no_target_hits += int(not pred.any())
            return float(not pred.any())
        target = target.astype(bool)
        i = float(np.logical_and(pred, target).sum())
        u = float(np.logical_or(pred, target).sum())
        self.inter += i
        self.union += u
        iou = i / u if u > 0 else 0.0
        self.ious.append(iou)
        return iou

    def summary(self) -> dict[str, float]:
        out = {
            "cIoU": self.inter / self.union if self.union > 0 else 0.0,
            "mIoU": float(np.mean(self.ious)) if self.ious else 0.0,
            "prec@0.5": float(np.mean([x >= 0.5 for x in self.ious])) if self.ious else 0.0,
            "n": float(len(self.ious) + self.no_target_total),
            "ms": float(np.mean(self.times_ms)) if self.times_ms else 0.0,
        }
        if self.no_target_total:
            out["no_target_acc"] = self.no_target_hits / self.no_target_total
        return out
