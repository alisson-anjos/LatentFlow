"""Ring buffer of one sign bit per element and step, packed eight elements per byte."""

from __future__ import annotations

from typing import Any

import torch


def pack(bits: torch.Tensor) -> torch.Tensor:
    flat = bits.reshape(-1).to(torch.uint8)
    flat = torch.nn.functional.pad(flat, (0, (-flat.numel()) % 8))
    weights = 1 << torch.arange(8, device=flat.device, dtype=torch.uint8)
    return (flat.view(-1, 8) * weights).sum(-1, dtype=torch.uint8)


def new_state(numel: int, length: int, device: torch.device) -> dict[str, Any]:
    return {"sign_history": torch.zeros((length, (numel + 7) // 8), dtype=torch.uint8, device=device),
            "hist_idx": 0, "hist_fill": 0}


def push(state: dict[str, Any], bits: torch.Tensor) -> torch.Tensor | None:
    """Store this step's bits; once the window is full return it as (H, numel) in time order."""
    history = state["sign_history"]
    length = history.shape[0]
    history[state["hist_idx"]].copy_(pack(bits))
    state["hist_idx"] = (state["hist_idx"] + 1) % length
    state["hist_fill"] = min(length, state["hist_fill"] + 1)
    if state["hist_fill"] < length:
        return None
    ordered = torch.roll(history, -state["hist_idx"], dims=0)
    shifts = torch.arange(8, device=history.device, dtype=torch.uint8)
    return ((ordered.unsqueeze(-1) >> shifts) & 1).view(length, -1)[:, : bits.numel()]
