"""Several sets of adapter weights on one frozen model."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
from torch import nn

from latentflow.models.common.adapters import AdapterLinear


class AdapterRoles:
    """The model runs with one set at a time: ``use(name)``. ``use(None)`` is the frozen model, without any adapter."""

    def __init__(self, model: nn.Module, first: str) -> None:
        self.modules = [(name, module) for name, module in model.named_modules() if isinstance(module, AdapterLinear)]
        if not self.modules:
            raise RuntimeError("The model has no adapters.")
        self.sets: dict[str, dict[str, nn.Parameter]] = {
            first: {f"{path}.{name}": p for path, module in self.modules for name, p in module.named_parameters(recurse=False)}}
        self.active: str | None = first

    def copy(self, source: str, name: str) -> None:
        """A new set that starts as a copy of ``source``."""
        self.sets[name] = {key: nn.Parameter(p.detach().clone()) for key, p in self.sets[source].items()}

    def use(self, name: str | None) -> None:
        for path, module in self.modules:
            module.enabled = name is not None
            if name is not None:
                for own in list(module._parameters):
                    if f"{path}.{own}" in self.sets[name]:
                        module._parameters[own] = self.sets[name][f"{path}.{own}"]
        self.active = name

    @contextmanager
    def using(self, name: str | None) -> Iterator[None]:
        before = self.active
        self.use(name)
        try:
            yield
        finally:
            self.use(before)

    def parameters(self, name: str) -> list[nn.Parameter]:
        return [p for p in self.sets[name].values() if p.requires_grad]

    def state(self, name: str) -> dict[str, torch.Tensor]:
        return {key: p.detach().cpu() for key, p in self.sets[name].items()}

    @torch.no_grad()
    def load(self, name: str, state: dict[str, torch.Tensor]) -> None:
        if set(state) != set(self.sets[name]):
            raise RuntimeError("The saved training has other adapters than this workflow (Target Modules or Target Blocks changed).")
        for key, p in self.sets[name].items():
            p.copy_(state[key])

    @torch.no_grad()
    def follow(self, name: str, source: str, decay: float) -> None:
        """Move a slow average towards ``source``."""
        for key, p in self.sets[name].items():
            p.lerp_(self.sets[source][key], 1.0 - decay)
