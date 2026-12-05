"""GPTQ: rounding a weight one input feature at a time, spreading each rounding error over the features not yet
rounded so the layer's outputs on the calibration inputs change as little as possible (Frantar et al., 2022).

Works with any :class:`~latentflow.engine.model_tools.grids.Grid`: the grid is fitted first, so its scales and
codebook stay fixed and GPTQ only chooses which representable value each weight takes. Columns are visited in
order of decreasing input energy ("act order"); the grid always rounds a column with the scale of its own group.

A stack of matrices (the experts of a mixture-of-experts layer) is solved in one pass: every matrix has its own
Hessian, they share the visiting order, and the grid was fitted on the whole stack."""

from __future__ import annotations

import torch
from torch import Tensor

from latentflow.engine.model_tools.grids import Grid
from latentflow.models.common.convrot import rotate_groups


class Hessian:
    """Running ``2/n · Σ xᵀx`` of a layer's inputs (float32, on the device the inputs arrive on)."""

    def __init__(self, features: int, device: torch.device) -> None:
        self.matrix = torch.zeros(features, features, device=device, dtype=torch.float32)
        self.count = 0

    def add(self, inputs: Tensor) -> None:
        rows = inputs.reshape(-1, inputs.shape[-1]).float()
        if not rows.shape[0]:
            return
        total = self.count + rows.shape[0]
        self.matrix *= self.count / total
        self.matrix.addmm_(rows.t(), rows, alpha=2.0 / total)
        self.count = total


def rotate_hessian(hessian: Tensor, size: int) -> Tensor:
    """The Hessian of ConvRot-rotated inputs ``x·B`` (``B`` block diagonal, symmetric): ``Bᵀ·H·B``."""
    return rotate_groups(rotate_groups(hessian, size).transpose(-1, -2).contiguous(), size).transpose(-1, -2).contiguous()


def _inverse_factor(h: Tensor, damping: float) -> Tensor | None:
    """Upper Cholesky factor of ``H⁻¹`` after damping; None when ``H`` is not positive definite."""
    h = h.clone()
    mean = torch.diagonal(h, dim1=-2, dim2=-1).mean(-1, keepdim=True)
    torch.diagonal(h, dim1=-2, dim2=-1).add_(damping * mean)
    try:
        return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    except RuntimeError:
        return None


def gptq(weight: Tensor, hessian: Tensor, grid: Grid, block: int = 128, damping: float = 0.01,
         act_order: bool = True, rows: slice = slice(None)) -> Tensor:
    """``weight`` [N, K] or a stack [E, N, K] in the grid's basis, ``hessian`` [K, K] or [E, K, K] -> the chosen
    representable values, same shape. The grid was fitted on ``weight`` (a stack as one [E·N, K] matrix), or on a
    larger stack of which ``weight`` holds the grid's ``rows``."""
    stacked = weight.dim() == 3
    work = (weight if stacked else weight.unsqueeze(0)).float().clone()
    h = (hessian if stacked else hessian.unsqueeze(0)).float().clone()
    experts, outputs, columns = work.shape
    diagonal = torch.diagonal(h, dim1=-2, dim2=-1)
    dead = diagonal == 0  # features that never fired: their weights are rounded on their own
    diagonal[dead] = 1.0
    order = torch.argsort(diagonal.sum(0), descending=True) if act_order else torch.arange(columns, device=h.device)
    h = h[:, order][:, :, order]
    work = work[:, :, order]
    inverse = _inverse_factor(h, damping)
    if inverse is None:  # not positive definite even after damping: plain rounding
        flat = weight.float().reshape(-1, columns)
        return grid.round(flat, torch.arange(columns, device=weight.device), rows).reshape(weight.shape)
    result = torch.zeros_like(work)
    for start in range(0, columns, block):
        end = min(start + block, columns)
        chunk = work[:, :, start:end].clone()
        errors = torch.zeros_like(chunk)
        local = inverse[:, start:end, start:end]
        rounder = grid.rounder(order[start:end], rows)  # scales looked up once for the block
        for i in range(end - start):
            column = chunk[:, :, i]  # [E, N]
            rounded = rounder(i, column.reshape(-1)).reshape(experts, outputs)
            result[:, :, start + i] = rounded
            error = (column - rounded) / local[:, i, i].unsqueeze(1)
            chunk[:, :, i:] -= error.unsqueeze(2) * local[:, i, i:].unsqueeze(1)
            errors[:, :, i] = error
        work[:, :, end:] -= errors @ inverse[:, start:end, end:]
    restored = torch.empty_like(result)
    restored[:, :, order] = result
    return restored if stacked else restored[0]
