"""The routed experts of MAGI-2, taken from storage one group of neighbours at a time."""

from __future__ import annotations

from typing import Callable, Protocol

import torch
from torch import Tensor


def swiglu7(x: Tensor) -> Tensor:
    """Clamped SwiGLU of [gate | linear] features, in fp32."""
    gate, linear = x.chunk(2, dim=-1)
    gate, linear = gate.float().clamp(max=7.0), linear.float().clamp(-7.0, 7.0)
    return gate * torch.sigmoid(1.702 * gate) * (linear + 1)


class ExpertBank(Protocol):
    """The experts of one layer, counted over all heads."""

    group: int  # experts that are stored together
    rotate: Callable[[Tensor], Tensor] | None  # turns an input to the basis the weights are stored in

    def expect(self, groups: list[int]) -> None:
        """These groups will be asked for, in this order."""

    def load(self, group: int) -> tuple[Tensor, Tensor]:
        """(gate and up [group, 2 * f, d], down [group, d, f]) on the training device."""


def _run(rows: Tensor, counts: list[int], bank: ExpertBank, gate_up: Tensor, down: Tensor) -> Tensor:
    """``rows`` are sorted by expert, ``counts`` says how many each expert has. Experts with a similar number of rows
    share a batched product, so little is padded."""
    starts, at = [], 0
    for count in counts:
        starts.append(at)
        at += count
    turn = bank.rotate or (lambda x: x)
    source, out = turn(rows), torch.zeros_like(rows)
    busy = sorted((e for e, n in enumerate(counts) if n), key=lambda e: -counts[e])
    for first in range(0, len(busy), 8):
        batch = busy[first:first + 8]
        longest = counts[batch[0]]
        where = torch.tensor([starts[e] for e in batch], device=rows.device)[:, None] + torch.arange(longest, device=rows.device)
        real = torch.arange(longest, device=rows.device) < torch.tensor([counts[e] for e in batch], device=rows.device)[:, None]
        padded = source[where.clamp(max=rows.shape[0] - 1)] * real[..., None]
        hidden = swiglu7(torch.bmm(padded, gate_up[batch].transpose(1, 2))).to(rows.dtype)
        result = torch.bmm(turn(hidden), down[batch].transpose(1, 2))
        out = out.index_put((where[real],), result[real])
    return out


class _FrozenGroup(torch.autograd.Function):
    """Differentiable in the rows. The weights are read again for the backward pass instead of being kept."""

    @staticmethod
    def forward(ctx, rows: Tensor, counts: list[int], bank: ExpertBank, group: int) -> Tensor:
        ctx.save_for_backward(rows)
        ctx.job = counts, bank, group
        return _run(rows, counts, bank, *bank.load(group))

    @staticmethod
    def backward(ctx, grad: Tensor):
        (rows,), (counts, bank, group) = ctx.saved_tensors, ctx.job
        with torch.enable_grad():
            rows = rows.detach().requires_grad_(True)
            result = _run(rows, counts, bank, *bank.load(group))
        return torch.autograd.grad(result, rows, grad)[0], None, None, None


def routed_experts(x: Tensor, probs: Tensor, ids: Tensor, bank: ExpertBank, num_experts: int) -> Tensor:
    """x [rows, heads, d]; probs and ids [heads, rows, top_k]. Returns every row's weighted sum, [rows, heads, d]."""
    rows, heads, width = x.shape
    top_k = ids.shape[-1]
    chosen = (ids + torch.arange(heads, device=ids.device)[:, None, None] * num_experts).flatten()
    order = torch.argsort(chosen, stable=True)
    head, row = order // (rows * top_k), order // top_k % rows
    weights = probs.flatten()[order]
    counts = torch.bincount(chosen, minlength=heads * num_experts).tolist()
    totals = [sum(counts[g:g + bank.group]) for g in range(0, len(counts), bank.group)]
    bank.expect([g for g, total in enumerate(totals) if total])
    out = torch.zeros(rows * heads, width, dtype=torch.float32, device=x.device)
    at = 0
    for group, total in enumerate(totals):
        if not total:
            continue
        span = slice(at, at + total)
        at += total
        inputs = x[row[span], head[span]]
        result = _FrozenGroup.apply(inputs, counts[group * bank.group:(group + 1) * bank.group], bank, group)
        out = out.index_add_(0, row[span] * heads + head[span], result.float() * weights[span, None])
    return out.view(rows, heads, width).to(x.dtype)
