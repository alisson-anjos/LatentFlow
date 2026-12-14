"""Follow dependencies through eager tensor operations during a sampled prediction."""

import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class OperationTrace(TorchDispatchMode):
    """Propagate module origins until the next module boundary, never activation data."""

    def __init__(self, trace):
        super().__init__()
        self.trace = trace
        self.origins = {}

    def lookup(self, tensor):
        entry = self.origins.get(id(tensor))
        if entry and entry[0]() is tensor and not tensor.is_inference() and tensor._version == entry[1]:
            return entry[2]
        return {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        from latentflow.training.atlas_trace import _tensors

        result = func(*args, **(kwargs or {}))
        if not self.trace.remaining:
            self.trace.partial = self.trace.limited = True
            return result
        try:
            # Unknown mutations, multi-output kernels and tensor factories cannot
            # safely be treated as a one-output dependency on all arguments.
            if func._schema.is_mutable or not isinstance(result, torch.Tensor) or result.is_inference():
                return result
            name = func._schema.name
            if name in {"aten::empty_like", "aten::zeros_like", "aten::ones_like", "aten::full_like",
                        "aten::rand_like", "aten::randn_like", "aten::new_empty", "aten::new_zeros"}:
                return result
            sources = {}
            for tensor in _tensors((args, kwargs)):
                entry = self.trace.source(tensor)
                if entry is not None:
                    if not self.trace.reserve():
                        return result
                    sources[entry] = (name,)
                else:
                    for origin, path in self.lookup(tensor).items():
                        if not self.trace.reserve():
                            return result
                        if len(path) >= 32:
                            self.trace.partial = True
                        else:
                            sources.setdefault(origin, (*path, name))
            if sources:
                self.origins[id(result)] = (weakref.ref(result), result._version, sources)
        except Exception:
            self.trace.partial = True
        return result
