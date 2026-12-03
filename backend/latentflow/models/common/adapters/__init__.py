"""Trainable adapters over frozen linear layers, one algorithm per module, saved in the layouts ComfyUI loads."""

from latentflow.models.common.adapters.layer import AdapterLinear
from latentflow.models.common.adapters.lora import LoRALinear
from latentflow.models.common.adapters.spec import DECOMPOSABLE, KINDS, AdapterSpec

__all__ = ["DECOMPOSABLE", "KINDS", "AdapterLinear", "AdapterSpec", "LoRALinear"]
