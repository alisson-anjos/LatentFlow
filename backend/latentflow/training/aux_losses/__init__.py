"""Auxiliary training losses (perceptual, frequency, ...) and the mixer that combines them with the main loss.

One module per concern: ``base`` (what a loss sees), ``schedule`` (its weight over time), one file per loss,
``mixer`` (combination strategies) and ``stack`` (reading them from the graph).
"""

from latentflow.training.aux_losses.base import AuxLoss, StepView
from latentflow.training.aux_losses.stack import AuxStack, build_aux_stack

__all__ = ["AuxLoss", "AuxStack", "StepView", "build_aux_stack"]
