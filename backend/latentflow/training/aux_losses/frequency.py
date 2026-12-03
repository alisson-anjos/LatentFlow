"""High frequency detail loss: distance between spectra, weighted towards fine structure. No weights needed."""

from __future__ import annotations

import torch
from torch import Tensor

from latentflow.training.aux_losses.base import AuxLoss, StepView


def high_frequency_distance(a: Tensor, b: Tensor) -> Tensor:
    difference = torch.fft.rfft2(a.float() - b.float(), norm="ortho").abs()
    rows = torch.fft.fftfreq(a.shape[-2], device=a.device)
    cols = torch.fft.rfftfreq(a.shape[-1], device=a.device)
    radius = (rows[:, None] ** 2 + cols[None, :] ** 2).sqrt()
    weight = radius / radius.max().clamp(min=1e-6)
    return (difference * weight).sum() / (weight.sum() * a.shape[0] * a.shape[1])


class FrequencyLoss(AuxLoss):
    color = "#f472b6"
    label = "FFT High-Frequency"

    def compare(self, view: StepView) -> Tensor:
        if self.params.get("decode_to_rgb", True):
            return high_frequency_distance(view.predicted_pixels(), view.target_pixels())
        return high_frequency_distance(view.predicted, view.clean)
