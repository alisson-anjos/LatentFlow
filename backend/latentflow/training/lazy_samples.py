"""Training samples encoded the first time a step draws them (Dataset Encoding: first use).

The training loop only indexes ``samples[i]`` and asks ``len(samples)``, so this list stands in for the list of
encoded samples: the first access encodes the item (through the trainer, which also saves it to the disk cache when
there is one) and keeps the result; later accesses return it. When every item is encoded, ``on_complete`` runs once
(the trainer unloads the encoders there).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Callable

import torch


class LazySamples(Sequence):
    def __init__(self, count: int, encode: Callable[[int], Any], on_complete: Callable[[], None] | None = None) -> None:
        self._samples: list[Any] = [None] * count
        self._encode = encode
        self._on_complete = on_complete
        self.encoded = 0

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> Any:  # type: ignore[override]
        sample = self._samples[index]
        if sample is None:
            with torch.no_grad():  # steps run with autograd on; encoding needs none
                sample = self._encode(index)
            self._samples[index] = sample
            self.encoded += 1
            if self.complete and self._on_complete is not None:
                done, self._on_complete = self._on_complete, None
                done()
        return sample

    @property
    def complete(self) -> bool:
        return self.encoded == len(self._samples)
