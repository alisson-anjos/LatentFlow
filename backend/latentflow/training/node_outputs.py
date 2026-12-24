"""The picture every data node shows while training: its own output for the sample on screen, not the end of the chain."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from latentflow.engine.data_pipeline import Item
from latentflow.execution.item_pictures import item_pictures

Pictures = dict[str, dict[str, Any]]  # node id -> {"preview_image", "guide_items"}


def moment(item: Item) -> float:
    """The second of the source shown for an item: the middle of its window, as the encoders show it."""
    return item.start + (item.frames or 1) // 2 / (item.fps or 24)


def _items(values: dict[str, Any]) -> list[Item]:
    """The items a node hands on; branches (a dataset switch) are read together."""
    streams = {port: value for port, value in values.items() if isinstance(value, list) and value and isinstance(value[0], Item)}
    main = [port for port in streams if port not in ("text", "guide")] or list(streams)[:1]
    return [item for port in main for item in streams[port]]


class NodeOutputs:
    """Built from the results of the data nodes; draws in one background thread so the training never waits for it."""

    def __init__(self, results: dict[str, Any]) -> None:
        self._by_node: dict[str, dict[Path, list[Item]]] = {}
        for node_id, result in results.items():
            found: dict[Path, list[Item]] = {}
            for item in _items(result.values):
                found.setdefault(item.path, []).append(item)
            if found:
                self._by_node[node_id] = found
        self._worker = ThreadPoolExecutor(1, thread_name_prefix="node-outputs")
        self._pending: tuple[int, Future] | None = None
        self._latest: tuple[int, Pictures] | None = None

    def _at(self, node_id: str, final: Item) -> Item | None:
        """``final`` as it was when it left the node."""
        files = self._by_node[node_id]
        states = [s for s in files.get(final.path, ()) if s.ops == final.ops[:len(s.ops)]]
        if states:
            state = next((s for s in states if (s.start, s.frames, s.bucket) == (final.start, final.frames, final.bucket)), states[0])
            # random operations draw with the seed the training uses, so every node shows the crop that is trained
            return replace(state, seed=final.draw_seed)
        guide = next((path for path in final.guides if path in files), None)  # a loader of guides, before the pair is made
        return replace(files[guide][0], seed=final.draw_seed) if guide else None

    def pictures(self, final: Item) -> Pictures:
        seconds = moment(final)
        sources: dict = {}
        out: Pictures = {}
        for node_id in self._by_node:
            state = self._at(node_id, final)
            if state is not None:
                target, guides = item_pictures(state, seconds, sources)
                out[node_id] = {"preview_image": target, "guide_items": guides}
        return out

    def show(self, index: int, final: Item, wait: float) -> tuple[int, Pictures] | None:
        """The newest finished drawing as (sample index, pictures); waits at most ``wait`` seconds for this sample."""
        if self._latest and self._latest[0] == index:
            return self._latest
        if self._pending is None:
            self._pending = (index, self._worker.submit(self.pictures, final))
        drawn, future = self._pending
        try:
            self._latest = (drawn, future.result(timeout=wait))
        except TimeoutError:
            return self._latest
        except Exception:
            pass  # a preview must not stop the training
        self._pending = None
        return self._latest

    def close(self) -> None:
        self._worker.shutdown(wait=False, cancel_futures=True)
