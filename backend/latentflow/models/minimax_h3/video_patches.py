"""Flexible patch sizes for the generated MiniMax-H3 video (the Patch Plan node).

The native token of H3 covers one latent step and 2 x 2 latent pixels (96 numbers): patch ``1x2x2``. A coarser
token packs several native patches:

* ``2x2x2``: two latent steps of one VAE block. The VAE encodes 17-frame blocks of five steps whose first step holds a
  single frame, so steps pair as (1, 2) and (3, 4) inside a block; a step without a partner keeps ``1x2x2``.
* ``1x4x4``: 2 x 2 native patches in space.
* ``2x4x4``: both.

Half the tokens make attention four times cheaper and halve the activation memory, which is what decides the
longest and largest video a GPU can generate.

A coarse token sits at the mean of the positions it covers. Its projections start from the native ones (as in
PPFlow): the input projection averages the native embeddings of its parts and the output projection gives every
part the same native prediction, so before any training a coarse token behaves like the native model looking at a
blurred input. Training then teaches the coarse projections, an optional per-size embedding and the adapter of the
transformer blocks to keep the detail.

The plan can switch size with the noise level: a coarse size at high noise (layout and motion) and a finer one at
low noise (detail), as in DDiT and PPFlow. Each size is trained only on its own noise range."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

NATIVE = "1x2x2"
NATIVE_DIM = 96
#: patch name -> (latent steps it may pair, side in native patches)
SIZES = {"1x2x2": (1, 1), "2x2x2": (2, 1), "1x4x4": (1, 2), "2x4x4": (2, 2)}
BLOCK_STEPS = 5  # latent steps per VAE block; the first one holds a single frame
FORMAT = "lf_h3_flex_patch_v1"
#: softplus(-2.9704...) ~= 0.05 (expected intra-patch signal/noise variance ratio for paired video tokens)
_INIT_SKIP_ALPHA = -2.9704143200926625


def key(steps: int, side: int) -> str:
    return f"{steps}x{2 * side}x{2 * side}"


def temporal_groups(steps: int, pair: bool) -> list[list[int]]:
    """Latent steps that share a token: (1, 2) and (3, 4) of every block when pairing, else one step each."""
    groups, k = [], 0
    while k < steps:
        if pair and k % BLOCK_STEPS in (1, 3) and k + 1 < steps:
            groups.append([k, k + 1])
            k += 2
        else:
            groups.append([k])
            k += 1
    return groups


def sizes_of(size: str) -> list[str]:
    """Every token size a plan of ``size`` produces (a lone step of a paired size keeps one step)."""
    steps, side = SIZES[size]
    return sorted({key(steps, side), key(1, side)})


@dataclass
class Groups:
    """How the native rows of one generated video form tokens: per size, ``(tokens, parts)`` native row indices."""

    keys: list[str]
    index: list[Tensor]
    native_rows: int

    @property
    def tokens(self) -> int:
        return sum(int(i.shape[0]) for i in self.index)

    def split(self, native: Tensor) -> list[Tensor]:
        """Native rows ``(rows, 96)`` -> per size ``(tokens, parts * 96)``."""
        return [native[i.to(native.device)].reshape(i.shape[0], -1) for i in self.index]

    def join(self, parts: list[Tensor]) -> Tensor:
        """The inverse of ``split``."""
        first = parts[0]
        out = first.new_empty(self.native_rows, NATIVE_DIM)
        for i, rows in zip(self.index, parts):
            out[i.reshape(-1).to(out.device)] = rows.reshape(-1, NATIVE_DIM)
        return out

    def positions(self, native: Tensor) -> Tensor:
        """Rotary positions ``(rows, 3)`` of the native rows -> one per token: the mean of the positions it covers."""
        return torch.cat([native[i.to(native.device)].mean(1) for i in self.index])


def plan_groups(steps: int, height: int, width: int, size: str) -> Groups:
    """Tokens of a generated video of ``steps`` latent steps and ``height`` x ``width`` latent pixels."""
    if size not in SIZES:
        raise ValueError(f"Unknown patch size '{size}' (expected one of {', '.join(SIZES)}).")
    pair, side = SIZES[size]
    rows, cols = height // 2, width // 2
    if rows % side or cols % side:
        raise ValueError(f"Patch {size} needs a picture whose width and height are multiples of {32 * side} px "
                         f"(this one is {width * 16} x {height * 16}).")
    r = torch.arange(rows).reshape(rows // side, side, 1, 1)
    c = torch.arange(cols).reshape(1, 1, cols // side, side)
    spatial = (r * cols + c).permute(0, 2, 1, 3).reshape(-1, side * side)  # (blocks, side * side), row-major parts
    buckets: dict[str, list[Tensor]] = {}
    for group in temporal_groups(steps, pair == 2):
        offsets = torch.tensor(group)[:, None, None] * (rows * cols)  # (len, 1, 1)
        parts = (offsets + spatial[None]).permute(1, 0, 2).reshape(spatial.shape[0], -1)  # step-major parts
        buckets.setdefault(key(len(group), side), []).append(parts)
    keys = sorted(buckets)
    return Groups(keys, [torch.cat(buckets[k]) for k in keys], steps * rows * cols)


class FlexPatch(nn.Module):
    """The trained part of a Patch Plan: input and output projections per coarse size and a per-size embedding.

    It counts as an adapter: it is saved and resumed with the LoRA and bypassed when the frozen base model runs
    (``lora_disabled``), so Prior Preservation and Distill from Base compare against the native model."""

    saved_with_adapters = True

    def __init__(self, width: int, fine: str, coarse: str = "none", coarse_from: float = 0.7,
                 level_embedding: bool = True) -> None:
        super().__init__()
        if fine not in SIZES or (coarse != "none" and coarse not in SIZES):
            raise ValueError(f"Patch Plan: unknown patch size (fine '{fine}', coarse '{coarse}').")
        self.fine, self.coarse, self.coarse_from = fine, (None if coarse in ("none", fine) else coarse), float(coarse_from)
        self.enabled = True
        names = sorted({*sizes_of(fine), *(sizes_of(self.coarse) if self.coarse else [])} - {NATIVE})
        self.names = names
        self.proj_in = nn.ModuleDict({n: nn.Linear(NATIVE_DIM * self.parts(n), width) for n in names})
        self.proj_out = nn.ModuleDict({n: nn.Linear(width, NATIVE_DIM * self.parts(n)) for n in names})
        self.level = nn.ParameterDict({n: nn.Parameter(torch.zeros(width)) for n in names}) if level_embedding else None
        self.skip_alpha = nn.ParameterDict({n: nn.Parameter(torch.full((NATIVE_DIM,), _INIT_SKIP_ALPHA)) for n in names})
        self._groups: dict[tuple[int, int, int, str], Groups] = {}

    @staticmethod
    def parts(name: str) -> int:
        steps, h, w = (int(v) for v in name.split("x"))
        return steps * (h // 2) * (w // 2)

    @property
    def changes_anything(self) -> bool:
        return bool(self.names)

    def config(self) -> dict[str, object]:
        return {"format": FORMAT, "fine": self.fine, "coarse": self.coarse or "none", "coarse_from": self.coarse_from,
                "level_embedding": self.level is not None, "sizes": self.names}

    @torch.no_grad()
    def init_from(self, native_in: nn.Linear, native_out: nn.Linear) -> None:
        """PPFlow start: input = mean of the native embeddings of the parts, output = the native prediction per part."""
        for name in self.names:
            n = self.parts(name)
            proj_in, proj_out = self.proj_in[name], self.proj_out[name]
            proj_in.weight.copy_(native_in.weight.float().repeat(1, n) / n)
            proj_in.bias.copy_(native_in.bias.float())
            proj_out.weight.copy_(native_out.weight.float().repeat(n, 1))
            proj_out.bias.copy_(native_out.bias.float().repeat(n))

    def size_for(self, level: float) -> str:
        """The patch used at a noise level (1: pure noise)."""
        return self.coarse if self.coarse and level >= self.coarse_from else self.fine

    def groups(self, steps: int, height: int, width: int, level: float) -> Groups | None:
        """Tokens of the generated video at this noise level; None when the native patch is used."""
        size = self.size_for(level)
        if size == NATIVE:
            return None
        cache = (steps, height, width, size)
        if cache not in self._groups:
            self._groups[cache] = plan_groups(steps, height, width, size)
        return self._groups[cache]

    def embed(self, parts: list[Tensor], groups: Groups, native_in: nn.Linear) -> Tensor:
        out = []
        for name, rows in zip(groups.keys, parts):
            if name == NATIVE:
                out.append(native_in(rows.to(native_in.bias.dtype)))
                continue
            proj = self.proj_in[name]
            token = proj(rows.to(proj.bias.dtype))
            out.append(token + self.level[name].to(token.dtype) if self.level is not None else token)
        return torch.cat(out)

    def project(self, hidden: Tensor, groups: Groups, native_out: nn.Linear,
                parts: list[Tensor] | None = None, level: float | None = None) -> Tensor:
        """Final hidden states of the tokens -> native rows ``(rows, 96)`` of the generated video."""
        parts_out, start = [], 0
        inputs = parts if parts is not None else [None] * len(groups.keys)
        for name, index, inp in zip(groups.keys, groups.index, inputs):
            rows = hidden[start:start + index.shape[0]]
            start += index.shape[0]
            if name == NATIVE:
                parts_out.append(native_out(rows.to(native_out.bias.dtype)).float())
                continue
            proj = self.proj_out[name]
            out = proj(rows.to(proj.bias.dtype)).float()
            if inp is not None and level is not None:
                x = inp.to(out.device, dtype=torch.float32).reshape(index.shape[0], -1, NATIVE_DIM)
                delta = x - x.mean(dim=1, keepdim=True)
                alpha = F.softplus(self.skip_alpha[name].float())
                s = float(level)
                weight = (s - (1.0 - s) * alpha) / (s * s + (1.0 - s) * (1.0 - s) * alpha + 1e-6)
                out = out - (delta * weight).reshape(index.shape[0], -1)
            parts_out.append(out)
        return groups.join(parts_out)

    # --- saving with the adapter -------------------------------------------------------
    def adapter_state(self, prefix: str, dtype: torch.dtype) -> dict[str, Tensor]:
        state = {f"{prefix}.{name}": value.detach().to(dtype).contiguous() for name, value in self.state_dict().items()}
        state[f"{prefix}.config"] = torch.tensor(list(json.dumps(self.config(), sort_keys=True).encode()), dtype=torch.uint8)
        return state

    def load_adapter_state(self, prefix: str, state: dict[str, Tensor]) -> set[str]:
        """Load the saved projections; returns the keys used. A LoRA saved without a Patch Plan leaves the native
        start in place (warm start from a plain LoRA); a plan with other sizes is refused."""
        stem = prefix + "."
        saved = {k[len(stem):]: v for k, v in state.items() if k.startswith(stem)}
        if not saved:
            return set()
        stored = json.loads(bytes(saved.pop("config").tolist()).decode()) if "config" in saved else {}
        if stored.get("sizes", self.names) != self.names or ("level.%s" % self.names[0] in saved) != (self.level is not None):
            raise RuntimeError(f"{prefix}: the checkpoint was trained with another Patch Plan ({stored or 'unknown'})")
        own = self.state_dict()
        missing = set(own) - set(saved)
        if any(not k.startswith("skip_alpha.") for k in missing):
            raise RuntimeError(f"{prefix}: missing Patch Plan weights ({sorted(missing)})")
        merged = {**own, **{k: v.to(own[k].dtype) for k, v in saved.items()}}
        self.load_state_dict(merged)
        return {stem + k for k in saved} | ({stem + "config"} if stored else set())


@dataclass
class Route:
    """What the transformer needs to run the generated video with a Patch Plan."""

    flex: FlexPatch
    groups: Groups
    parts: list[Tensor] = field(default_factory=list)  # per size (tokens, parts * 96)
    level: float | None = None

    def embed(self, native_in: nn.Linear) -> Tensor:
        return self.flex.embed(self.parts, self.groups, native_in)

    def project(self, hidden: Tensor, native_out: nn.Linear) -> Tensor:
        return self.flex.project(hidden, self.groups, native_out, self.parts, self.level)
