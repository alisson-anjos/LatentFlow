"""QTIP weights: every value pair is one edge of a trellis with 1024 edges (2 or 1.5 bits per weight)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

FORMATS = ("qtip_tcq_2bit", "qtip_tcq_15bit")


def _edges_2bit(packed: Tensor) -> Tensor:
    """Two 4 bit symbols per byte, the low one first; an edge is the last 2 + 4 bits before a symbol, and the symbol."""
    data = packed.to(torch.int32)
    symbols = torch.stack([data & 0xF, data >> 4], dim=-1).flatten(-2)
    before = F.pad(symbols[:, :-1], (1, 0))
    earlier = F.pad(symbols[:, :-2], (2, 0))
    return ((earlier & 0x3) << 8) | (before << 4) | symbols


def _edges_15bit(packed: Tensor) -> Tensor:
    """Eight 3 bit symbols in three bytes, the high bits first; an edge is the last 7 bits before a symbol, and the symbol."""
    data = packed.reshape(packed.shape[0], -1, 3).to(torch.int32)
    state = F.pad(data[:, :-1, 2] & 0x7F, (1, 0))
    window = (state << 24) | (data[..., 0] << 16) | (data[..., 1] << 8) | data[..., 2]
    return torch.stack([(window >> (21 - 3 * step)) & 0x3FF for step in range(8)], dim=-1).flatten(-2)


def dequantize_qtip_rotated(packed: Tensor, relative: Tensor, channel: Tensor, codebook: Tensor, group_size: int, kind: str) -> Tensor:
    """[..., N, bytes] to [..., N, K] in the rotated basis."""
    rows = packed.reshape(-1, packed.shape[-1])
    edges = _edges_2bit(rows) if kind == "qtip_tcq_2bit" else _edges_15bit(rows)
    values = codebook.float()[edges.long()].flatten(-2)
    scale = relative.reshape(rows.shape[0], -1).float() * channel.reshape(-1, 1).float()
    values = values.view(rows.shape[0], -1, group_size) * scale[..., None]
    return values.to(torch.bfloat16).reshape(*packed.shape[:-1], -1)
