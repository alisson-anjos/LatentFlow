"""Sample direct tensor handoffs without retaining activations or autograd graphs."""

from collections import Counter
from contextlib import nullcontext
from typing import Any
import weakref

import torch


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item)


class ForwardTrace:
    """One prediction on the primary model. Indices follow inspect_model's named_modules order."""

    def __init__(self, step: int, rows: list[dict] | None = None):
        self._rows = rows
        self.step = step
        self.order: list[int] = []
        self.calls: Counter[int] = Counter()
        self.edges: Counter[tuple[int, int, tuple[int, ...], str]] = Counter()
        self._sources: dict[int, tuple[weakref.ReferenceType, int, int]] = {}
        self._ids: dict[int, int] = {}
        self.failed = False
        self.partial = False
        self.via = Counter()
        self.io = {}
        self.ops = None
        self.remaining = 65536
        self.limited = False

    def reserve(self):
        if self.remaining <= 0:
            self.partial = self.limited = True
            return False
        self.remaining -= 1
        return True

    def source(self, tensor):
        entry = self._sources.get(id(tensor))
        if entry and entry[0]() is tensor and not tensor.is_inference() and tensor._version == entry[2]:
            return entry[1]
        return None

    @staticmethod
    def _spec(tensor):
        return tuple(tensor.shape), str(tensor.dtype).removeprefix("torch.")

    def _before(self, module, args, kwargs):
        try:
            if not self.reserve():
                return
            target = self._ids[id(module)]
            self.calls[target] += 1
            self.order.append(target)
            for tensor in _tensors((args, kwargs)):
                if not self.reserve():
                    return
                spec = self._spec(tensor)
                self.io.setdefault(target, {}).setdefault("input", spec)
                source = self.source(tensor)
                if source is not None:
                    if source != target:
                        self.edges[source, target, *spec] += 1
                elif self.ops is not None:
                    for origin, path in self.ops.lookup(tensor).items():
                        if not self.reserve():
                            return
                        if origin != target:
                            self.via[origin, target, *spec, path] += 1
        except Exception:
            self.failed = True

    def _after(self, module, args, output):
        try:
            source = self._ids[id(module)]
            for tensor in _tensors(output):
                if not self.reserve():
                    return
                self.io.setdefault(source, {}).setdefault("output", self._spec(tensor))
                if not tensor.is_inference():
                    self._sources[id(tensor)] = (weakref.ref(tensor), source, tensor._version)
        except Exception:
            self.failed = True

    def predict(self, backend, *args, **kwargs):
        handles = []
        try:
            try:
                for index, (path, module) in enumerate(backend.transformer.named_modules()):
                    if index >= 8192:
                        self.partial = self.limited = True
                        break
                    if self._rows is not None and (index >= len(self._rows) or self._rows[index]["path"] != path):
                        self.failed = True
                        break
                    self._ids[id(module)] = index
                    handles.append(module.register_forward_pre_hook(self._before, with_kwargs=True))
                    handles.append(module.register_forward_hook(self._after))
                if not self.limited and self._rows is not None and len(self._ids) != len(self._rows):
                    self.failed = True
            except Exception:
                self.failed = True
            # Exceptions from the actual model must propagate. Never rerun a prediction.
            try:
                from latentflow.training.atlas_ops import OperationTrace
                self.ops = OperationTrace(self)
            except ImportError:
                self.partial = True
            with self.ops if self.ops is not None else nullcontext():
                return backend.predict(*args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
            self.ops = None
            self._sources.clear()
            self._ids.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"step": self.step, "order": self.order, "calls": list(self.calls.items()),
                "io": self.io, "partial": self.partial, "limited": self.limited,
                "via": [(a, b, count, shape, dtype, path) for (a, b, shape, dtype, path), count in self.via.items()],
                "edges": [(a, b, count, shape, dtype) for (a, b, shape, dtype), count in self.edges.items()]}
