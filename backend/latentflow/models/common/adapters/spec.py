"""Which algorithm the adapter node asked for, and how to build one layer of it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from latentflow.models.common.adapters.boft import BOFTLinear
from latentflow.models.common.adapters.full import FullDiffLinear
from latentflow.models.common.adapters.glora import GLoRALinear
from latentflow.models.common.adapters.ia3 import IA3Linear
from latentflow.models.common.adapters.layer import AdapterLinear
from latentflow.models.common.adapters.loha import LoHaLinear
from latentflow.models.common.adapters.lokr import LoKrLinear
from latentflow.models.common.adapters.lora import LoRALinear
from latentflow.models.common.adapters.oft import OFTLinear

KINDS = ("LoRA", "DoRA", "LoHa", "LoKr", "GLoRA", "OFT", "IA3", "BOFT", "Full (diff)")
#: algorithms whose weight change can also be weight-decomposed ("DoHa", "DoKr")
DECOMPOSABLE = ("LoRA", "LoHa", "LoKr")


@dataclass(frozen=True)
class AdapterSpec:
    kind: str = "LoRA"
    weight_decompose: bool = False
    factor: int = -1  # LoKr: size of the small matrix; OFT: block size
    decompose_both: bool = False

    @classmethod
    def of(cls, value: "AdapterSpec | bool | None") -> "AdapterSpec":
        if isinstance(value, AdapterSpec):
            return value
        return cls("DoRA" if value else "LoRA")

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "AdapterSpec":
        kind = str(params.get("adapter_type", "LoRA"))
        if kind not in KINDS:
            raise RuntimeError(f"Adapter type '{kind}' is not supported; use one of: {', '.join(KINDS)}.")
        return cls(kind, bool(params.get("weight_decompose", False)) and kind in DECOMPOSABLE,
                   int(params.get("factor", -1) or -1), bool(params.get("decompose_both", False)))

    @property
    def decomposed(self) -> bool:
        return self.kind == "DoRA" or self.weight_decompose

    @property
    def runs_base_layer(self) -> bool:
        """The frozen layer's own forward still runs, so a training adapter hooked on it (assistant.py) applies.
        Weight decomposition builds the weight itself and OFT turns the whole output, so they do not qualify."""
        return not self.decomposed and self.kind != "OFT"

    def build(self, base: nn.Linear, rank: int, alpha: float, device: torch.device | None = None) -> AdapterLinear:
        if self.kind in ("LoRA", "DoRA"):
            layer: AdapterLinear = LoRALinear(base, rank, alpha, False, device)
        elif self.kind == "LoHa":
            layer = LoHaLinear(base, rank, alpha, device)
        elif self.kind == "LoKr":
            layer = LoKrLinear(base, rank, alpha, self.factor, self.decompose_both, device)
        elif self.kind == "GLoRA":
            layer = GLoRALinear(base, rank, alpha, device)
        elif self.kind == "OFT":
            layer = OFTLinear(base, rank, alpha, self.factor, device)
        elif self.kind == "IA3":
            layer = IA3Linear(base, rank, alpha, device)
        elif self.kind == "BOFT":
            layer = BOFTLinear(base, rank, alpha, self.factor, device)
        else:
            layer = FullDiffLinear(base, rank, alpha, device)
        if self.decomposed:
            layer.decompose_weight()
        return layer
