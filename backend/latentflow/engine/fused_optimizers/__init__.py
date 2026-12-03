"""Optimizers that update each parameter inside the backward pass, one module per algorithm."""

from latentflow.engine.fused_optimizers.automagic2 import Automagic2
from latentflow.engine.fused_optimizers.automagic3 import Automagic3
from latentflow.engine.fused_optimizers.automagic4 import Automagic4
from latentflow.engine.fused_optimizers.base import FusedBackwardOptimizer

__all__ = ["Automagic2", "Automagic3", "Automagic4", "FusedBackwardOptimizer"]
