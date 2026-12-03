"""Per-step loss weights and gradient clipping shared by the single GPU and the data parallel loops."""

from __future__ import annotations

import torch


def min_snr_weight(sigma: float, gamma: float) -> float:
    """Min-SNR-gamma for a velocity target (Hang et al. 2023): easy, low-noise steps stop dominating.

    In flow matching ``x = (1 - sigma) data + sigma noise``, so SNR = ((1 - sigma) / sigma)^2. 0 turns it off.
    """
    if gamma <= 0:
        return 1.0
    sigma = min(max(float(sigma), 1e-4), 1.0 - 1e-4)
    snr = ((1.0 - sigma) / sigma) ** 2
    return min(snr, gamma) / (snr + 1.0)


def clip_gradients(parameters, limit: float) -> float:
    """Clips to ``limit`` and returns the norm before clipping; 0 or less only measures."""
    return float(torch.nn.utils.clip_grad_norm_(parameters, limit if limit > 0 else float("inf")))


def steps_for_epochs(items: int, epochs: int, per_step: int) -> int:
    """Optimiser steps that show every item ``epochs`` times when ``per_step`` items go into one step."""
    return max(1, epochs * -(-items // max(1, per_step)))
