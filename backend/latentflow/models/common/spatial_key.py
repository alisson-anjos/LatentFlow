"""Spatial Plato's Key: gives back the detail lost when 2 x 2 tokens of a picture or video are merged into one.

A model that runs some blocks on merged tokens knows only one change per cell afterwards. The key predicts how that
change differs between the four tokens of the cell. It follows Plato's Key v2 (Span-Flow):

1. An *anchor*: a low-rank linear map, solved in closed form from paired states (reduced-rank ridge regression). It is
   never trained by gradients; without a solution it is zero.
2. A few small *flow* blocks (depthwise convolutions over space and time, SwiGLU) that start at zero and learn what a
   linear map cannot.

The output always has zero mean over a cell, so the key can add detail but cannot move what the merged blocks decided
for the cell. Nothing here depends on one model: it only needs a width and a (steps, rows, columns) grid."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

Grid = tuple[int, int, int]  # steps, rows, columns of the native tokens
_EPS = 1e-6


def cell_mean(x: Tensor, grid: Grid) -> Tensor:
    """``(tokens, width)`` in raster order -> the mean of every 2 x 2 cell, given to its four tokens."""
    return spread(merge(x, grid), grid)


def merge(x: Tensor, grid: Grid) -> Tensor:
    """``(steps * rows * cols, width)`` -> ``(steps * rows/2 * cols/2, width)``: the mean of every cell."""
    steps, rows, cols = grid
    return x.reshape(steps, rows // 2, 2, cols // 2, 2, -1).mean((2, 4)).reshape(-1, x.shape[-1])


def spread(cells: Tensor, grid: Grid) -> Tensor:
    """The value of a cell repeated on its four tokens."""
    steps, rows, cols = grid
    x = cells.reshape(steps, rows // 2, 1, cols // 2, 1, -1).expand(-1, -1, 2, -1, 2, -1)
    return x.reshape(steps * rows * cols, -1)


def slope(cells: Tensor, grid: Grid) -> Tensor:
    """How the cells vary around a token: bilinear interpolation minus the mean of its cell."""
    steps, rows, cols = grid
    picture = cells.reshape(steps, rows // 2, cols // 2, -1).permute(0, 3, 1, 2)
    smooth = F.interpolate(picture.float(), size=(rows, cols), mode="bilinear", align_corners=False)
    smooth = smooth.permute(0, 2, 3, 1).reshape(steps * rows * cols, -1)
    return smooth - cell_mean(smooth, grid)


def channel_size(x: Tensor) -> Tensor:
    return x.detach().float().square().mean(0).sqrt().clamp(min=_EPS)


class FlowBlock(nn.Module):
    """Neighbours in space, then in time, then a gated layer; every branch starts at zero."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm_mix, self.norm_gate = nn.LayerNorm(width), nn.LayerNorm(width)
        self.space = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.time = nn.Conv1d(width, width, 3, padding=1, groups=width)
        self.mix = nn.Linear(width, width)
        self.gate = nn.Linear(width, 4 * width)
        self.out = nn.Linear(2 * width, width)
        for layer in (self.mix, self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor, grid: Grid, noise: Tensor) -> Tensor:
        steps, rows, cols = grid
        h = self.norm_mix(x) + noise
        h = self.space(h.reshape(steps, rows, cols, -1).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        h = h.reshape(steps, rows * cols, -1)
        h = h + self.time(h.permute(1, 2, 0)).permute(2, 0, 1)
        x = x + self.mix(F.silu(h.reshape(x.shape[0], -1)))
        gate, up = self.gate(self.norm_gate(x)).chunk(2, dim=-1)
        return x + self.out(F.silu(gate) * up)


class SpatialKey(nn.Module):
    """``forward(fine, change, grid, level)`` -> the detail to add to every native token.

    ``fine``: native tokens before the merged blocks; ``change``: what those blocks added to every cell;
    ``level``: noise level (1 is pure noise). Inputs and output are scaled per channel, so a few very large channels
    do not hide the others: the output follows the size of ``change`` times ``gain``, the measured size of the lost detail
    relative to it."""

    def __init__(self, width: int, rank: int = 256, blocks: int = 2) -> None:
        super().__init__()
        self.width, self.rank = width, rank
        self.register_buffer("gain", torch.ones(width))
        self.anchor_in = nn.Linear(2 * width, rank, bias=False)
        self.anchor_out = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.anchor_out.weight)
        for layer in (self.anchor_in, self.anchor_out):
            layer.weight.requires_grad_(False)
        self.flow_in = nn.Linear(2 * width, rank) if blocks else None
        self.noise = nn.Sequential(nn.Linear(3, rank), nn.SiLU(), nn.Linear(rank, rank)) if blocks else None
        self.flow = nn.ModuleList(FlowBlock(rank) for _ in range(blocks))
        self.flow_out = nn.Linear(rank, width) if blocks else None
        self.flow_norm = nn.LayerNorm(rank) if blocks else None
        if blocks:
            nn.init.normal_(self.flow_in.weight)  # the input is divided by sqrt(2 * width): see forward
            nn.init.zeros_(self.flow_in.bias)
            nn.init.zeros_(self.flow_out.weight)
            nn.init.zeros_(self.flow_out.bias)

    @staticmethod
    def features(fine: Tensor, change: Tensor, grid: Grid) -> tuple[Tensor, Tensor]:
        """Scaled inputs ``(tokens, 2 * width)`` and the per-channel size of the change, which scales the output."""
        detail = fine.float() - cell_mean(fine.float(), grid)
        around = slope(change, grid)
        return torch.cat((detail / channel_size(detail), around / channel_size(around)), dim=-1), channel_size(change)

    def forward(self, fine: Tensor, change: Tensor, grid: Grid, level: float) -> Tensor:
        steps, rows, cols = grid
        if rows % 2 or cols % 2 or fine.shape[0] != steps * rows * cols:
            raise ValueError(f"Spatial Key: {tuple(fine.shape)} does not fit a grid of {grid} with 2 x 2 cells.")
        x, size = self.features(fine, change, grid)
        out = self.anchor_out(self.anchor_in(x)).float()
        if self.flow_out is not None:
            s = torch.tensor([[level, level * level, (1.0 - level) ** 2]], device=x.device, dtype=torch.float32)
            # thousands of inputs feed every unit; the scale keeps one optimizer step from moving it by its whole range
            noise, h = self.noise(s), self.flow_in(x / x.shape[-1] ** 0.5)
            for block in self.flow:
                h = block(h, grid, noise)
            out = out + self.flow_out(self.flow_norm(h)).float()
        return (out - cell_mean(out, grid)) * (size * self.gain)


def lost_detail(fine: Tensor, target: Tensor, grid: Grid) -> Tensor:
    """What merging loses: the part of the native change that differs between the tokens of a cell."""
    change = target.float() - fine.float()
    return change - cell_mean(change, grid)


def missing_share(restored: Tensor, fine: Tensor, target: Tensor, grid: Grid) -> Tensor:
    """Share of the lost detail that ``restored`` (the output of a key) does not bring back, averaged over the channels:
    1 with no key, 0 if perfect."""
    lost = lost_detail(fine, target, grid)
    return ((restored - lost) / channel_size(lost)).square().mean()


class KeyFit:
    """Closed-form anchor: collects paired states, then solves the best map of a given rank."""

    def __init__(self, width: int, device: torch.device) -> None:
        self.xx = torch.zeros(2 * width, 2 * width, device=device)
        self.xy = torch.zeros(2 * width, width, device=device)
        self.yy = torch.zeros(width, device=device)
        self.rows = 0

    @torch.no_grad()
    def add(self, fine: Tensor, change: Tensor, target: Tensor, grid: Grid, chunk: int = 4096) -> None:
        """``target``: native tokens after the blocks that will be merged."""
        x, size = SpatialKey.features(fine, change, grid)
        y = lost_detail(fine, target, grid).div_(size)
        for a, b in zip(x.split(chunk), y.split(chunk)):
            self.xx += a.T @ a
            self.xy += a.T @ b
            self.yy += b.square().sum(0)
        self.rows += x.shape[0]

    @torch.no_grad()
    def solve(self, key: SpatialKey, ridge: float = 0.03, anchor: bool = True) -> float:
        """Writes the gain and the anchor of ``key``; returns the share of the lost detail the anchor explains on the
        collected states. ``anchor=False`` only measures the gain."""
        if not self.rows:
            raise RuntimeError("Spatial Key: no paired states were collected.")
        gain = (self.yy / self.rows).sqrt().clamp(min=_EPS)
        key.gain.copy_(gain)
        if not anchor:
            return 0.0
        self.xy /= gain  # every channel of the output counts the same
        if self.xx.is_cuda:
            torch.cuda.empty_cache()  # the solvers allocate outside PyTorch's cache
            free, _ = torch.cuda.mem_get_info(self.xx.device)
            if free < 8 * self.xx.numel() * self.xx.element_size():
                self.xx, self.xy = self.xx.cpu(), self.xy.cpu()
        xx = self.xx.clone()
        xx.diagonal().add_(ridge * xx.diagonal().mean() + _EPS)
        weight = torch.cholesky_solve(self.xy, torch.linalg.cholesky(xx))
        fitted = weight.T @ self.xx @ weight
        _, axes = torch.linalg.eigh((fitted + fitted.T) / 2)
        axes = axes[:, -key.rank:]  # the output directions that carry most of the prediction
        down = weight @ axes
        key.anchor_in.weight.copy_(F.pad(down.T, (0, 0, 0, key.rank - axes.shape[1])))
        key.anchor_out.weight.copy_(F.pad(axes, (0, key.rank - axes.shape[1])))
        full = down @ axes.T
        gained = 2.0 * float((full * self.xy).sum()) - float((full * (self.xx @ full)).sum())
        return gained / (self.rows * full.shape[1])
