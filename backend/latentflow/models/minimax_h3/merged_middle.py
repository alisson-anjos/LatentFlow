"""Merged middle blocks of the MiniMax-H3 Video transformer (the Merged Middle node).

The first and last blocks see the native tokens (32 px); the blocks between them see one token per 2 x 2 cell (64 px,
patch ``1x4x4``). What the merged blocks add to a cell is given back to its four tokens, which keep their own detail
from the first blocks. A ``SpatialKey`` then predicts the part of the change that differs inside the cell.

It counts as an adapter: saved with the LoRA and bypassed when the frozen base model runs. While bypassed it can keep
the native state at its exit, which is the target of the closed-form key and of the inner match loss."""

from __future__ import annotations

import json
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from latentflow.models.common.spatial_key import Grid, KeyFit, SpatialKey, merge, missing_share, spread
from latentflow.models.minimax_h3.layers import rotary

FORMAT = "lf_h3_merged_middle_v1"


@dataclass
class _Open:
    """What is needed to return to native tokens."""

    fine: Tensor
    before: Tensor
    others: Tensor  # rows of the sequence that are not the generated video
    video: Tensor  # rows of the generated video


class MergedMiddle(nn.Module):
    saved_with_adapters = True

    def __init__(self, width: int, first: int = 4, last: int = 16, noise_from: float = 0.0, noise_to: float = 1.0,
                 key: dict | None = None) -> None:
        super().__init__()
        if first < 0 or last < 0 or not 0.0 <= noise_from < noise_to <= 1.0:
            raise ValueError("Merged Middle: check the native blocks and the noise range.")
        self.first, self.last, self.noise_from, self.noise_to = first, last, float(noise_from), float(noise_to)
        self.key_config = dict(key) if key else None
        self.key = SpatialKey(width, **self.key_config) if self.key_config else None
        self.enabled = True
        self.capture = False  # keep the states the closed form and the match loss need
        self.target: Tensor | None = None  # native state at the exit, from the frozen model
        self.last_open: tuple[Tensor, Tensor, Tensor, Grid] | None = None  # fine, change, detail of the key, grid

    def config(self) -> dict[str, object]:
        return {"format": FORMAT, "first": self.first, "last": self.last, "noise_from": self.noise_from,
                "noise_to": self.noise_to, "key": self.key_config}

    def span(self, layers: int) -> tuple[int, int]:
        """First and last merged block."""
        begin, stop = self.first, layers - self.last - 1
        if stop < begin:
            raise ValueError(f"Merged Middle: {self.first} + {self.last} native blocks leave none of the {layers} to merge.")
        return begin, stop

    def in_range(self, level: float) -> bool:
        return self.noise_from <= level <= self.noise_to

    # --- the two ends of the merged range -------------------------------------------------
    def open(self, x: Tensor, rows: Tensor, positions: Tensor, video: Tensor, grid: Grid):
        """Native sequence -> merged sequence: ``(state, x, rows, cos, sin)``. Attention does not depend on row order."""
        if grid[1] % 2 or grid[2] % 2:
            raise ValueError("Merged Middle needs a picture whose width and height are multiples of 64 px.")
        keep = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        keep[video] = False
        others = keep.nonzero()[:, 0]
        fine = x.index_select(0, video)
        before = merge(fine.float(), grid).to(x.dtype)
        cells = merge(positions.index_select(0, video), grid)
        cos, sin = rotary(torch.cat((positions.index_select(0, others), cells)))
        tags = torch.cat((rows.index_select(0, others), rows.index_select(0, video[:1]).expand(before.shape[0])))
        return _Open(fine, before, others, video), torch.cat((x.index_select(0, others), before)), tags, cos, sin

    def close(self, state: _Open, x: Tensor, grid: Grid, level: float) -> Tensor:
        count = state.others.shape[0]
        change = x[count:].float() - state.before.float()
        native = state.fine.float() + spread(change, grid)
        detail = None
        if self.key is not None:
            with torch.autocast(x.device.type, enabled=False):
                detail = self.key(state.fine, change, grid, level)
            native = native + detail
        if self.capture and detail is not None:
            self.last_open = (state.fine, change, detail, grid)
        out = x.new_empty(count + state.video.shape[0], x.shape[1])
        out = out.index_copy(0, state.others, x[:count])
        return out.index_copy(0, state.video, native.to(x.dtype))

    # --- learning from the frozen model ----------------------------------------------------
    def match_loss(self) -> Tensor | None:
        """Share of the detail lost in the merged blocks that the key does not bring back (1: no key, 0: perfect)."""
        if self.last_open is None or self.target is None:
            return None
        fine, _, detail, grid = self.last_open
        target = self.target.to(detail.device)
        self.last_open = self.target = None
        return missing_share(detail, fine, target, grid)

    def take_pair(self) -> tuple[Tensor, Tensor, Tensor, Grid] | None:
        """The states of the last two runs, ``(fine, change, target, grid)``, for the closed form."""
        if self.last_open is None or self.target is None:
            return None
        fine, change, _, grid = self.last_open
        target, self.last_open, self.target = self.target, None, None
        return fine, change, target.to(fine.device), grid

    # --- saving with the adapter -----------------------------------------------------------
    def adapter_state(self, prefix: str, dtype: torch.dtype) -> dict[str, Tensor]:
        state = {f"{prefix}.{name}": value.detach().to(dtype).contiguous() for name, value in self.state_dict().items()}
        state[f"{prefix}.config"] = torch.tensor(list(json.dumps(self.config(), sort_keys=True).encode()), dtype=torch.uint8)
        return state

    def load_adapter_state(self, prefix: str, state: dict[str, Tensor]) -> set[str]:
        """A plain LoRA leaves the key at its start; a key of another shape or place is refused."""
        stem = prefix + "."
        saved = {k[len(stem):]: v for k, v in state.items() if k.startswith(stem)}
        if not saved:
            return set()
        stored = json.loads(bytes(saved.pop("config").tolist()).decode()) if "config" in saved else {}
        same = all(stored.get(k) == self.config()[k] for k in ("first", "last", "key"))
        own = self.state_dict()
        if not same or set(own) != set(saved):
            raise RuntimeError(f"{prefix}: the checkpoint was trained with another Merged Middle ({stored or 'unknown'})")
        self.load_state_dict({k: v.to(own[k].dtype) for k, v in saved.items()})
        return {stem + k for k in saved} | {stem + "config"}


@dataclass
class MiddleRoute:
    """One forward pass: where the generated video sits and at which noise level."""

    module: MergedMiddle
    grid: Grid
    level: float
    begin: int
    stop: int

    @property
    def merges(self) -> bool:
        return self.module.enabled and self.module.in_range(self.level)
