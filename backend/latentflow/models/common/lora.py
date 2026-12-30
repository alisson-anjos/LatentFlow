"""Putting adapters (LoRA, DoRA and the LyCORIS algorithms) on a model, saving and loading them in ComfyUI's layout."""

from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path
from typing import Sequence

import torch
from torch import nn

from latentflow.models.common.adapters import AdapterLinear, AdapterSpec, LoRALinear

PREFIX = "diffusion_model."


def _extras(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Trained modules that are not adapted layers but travel with the adapter (``saved_with_adapters``), such as
    the projections of a Patch Plan: saved and resumed with it and bypassed with it."""
    return [(name, m) for name, m in model.named_modules() if getattr(m, "saved_with_adapters", False)]


@contextmanager
def lora_disabled(model: nn.Module):
    """Run the frozen base model: every adapter (and every module saved with the adapters) is bypassed."""
    adapters = [m for m in model.modules() if isinstance(m, AdapterLinear)] + [m for _, m in _extras(model)]
    for adapter in adapters:
        adapter.enabled = False
    try:
        yield
    finally:
        for adapter in adapters:
            adapter.enabled = True


_BLOCK_CONTAINER_RE = re.compile(
    r"(?:^|\.)(double_blocks|single_blocks|transformer_blocks|blocks|layers)\.(\d+)\."
)


def parse_block_filter(spec: str) -> list[tuple[str | None, int, int]]:
    """Parse block ranges such as ``'0-7'``, ``'single_blocks:1-16'``, or ``'double_blocks:0-7,single_blocks:0-1'``."""
    raw = str(spec or "").strip()
    if not raw:
        return []
    clauses: list[tuple[str | None, int, int]] = []
    for item in raw.split(","):
        part = item.strip()
        if not part:
            continue
        if ":" in part:
            container, span = (s.strip() for s in part.split(":", 1))
            if not container:
                raise ValueError(f"Invalid block filter clause '{part}': missing block group name before ':'.")
        else:
            container, span = None, part
        if "-" in span:
            lo_s, hi_s = (s.strip() for s in span.split("-", 1))
            if not lo_s.isdigit() or not hi_s.isdigit():
                raise ValueError(f"Invalid block range '{part}': expected integers.")
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"Invalid block range '{part}': start {lo} exceeds end {hi}.")
        else:
            if not span.isdigit():
                raise ValueError(f"Invalid block index '{part}': expected an integer or 'start-end' range.")
            lo = hi = int(span)
        clauses.append((container, lo, hi))
    return clauses


def matches_block_filter(name: str, spec: str) -> bool:
    """Return True if module ``name`` matches the parsed ``spec`` (or when ``spec`` is blank)."""
    clauses = parse_block_filter(spec)
    if not clauses:
        return True
    match = _BLOCK_CONTAINER_RE.search(name)
    if not match:
        return False
    container, index = match.group(1), int(match.group(2))
    return any((target is None or target == container) and lo <= index <= hi for target, lo, hi in clauses)


def matching_linears(
    model: nn.Module,
    patterns: Sequence[str],
    block_filter: str = "",
    exclude_prefixes: Sequence[str] = (),
) -> list[str]:
    """Names of the linear layers selected by regexes (and optional ``block_filter`` / ``exclude_prefixes``)."""
    compiled = [re.compile(rf"(^|\.)(?:{p})$") for p in patterns]
    parse_block_filter(block_filter)
    return [
        name
        for name, module in model.named_modules()
        if (isinstance(module, nn.Linear) or module.__class__.__name__ == "EntroPackLinear")
        and not any(name.startswith(prefix) for prefix in exclude_prefixes)
        and any(c.search(name) for c in compiled)
        and matches_block_filter(name, block_filter)
    ]


def inject_lora(
    model: nn.Module,
    patterns: Sequence[str],
    rank: int,
    alpha: float,
    adapter: AdapterSpec | bool = False,
    device: torch.device | None = None,
    block_filter: str = "",
    exclude_prefixes: Sequence[str] = (),
) -> list[nn.Parameter]:
    """Wrap the selected layers in place and return the trainable parameters. Everything else is frozen."""
    names = matching_linears(model, patterns, block_filter=block_filter, exclude_prefixes=exclude_prefixes)
    if not names:
        detail = f" matching block filter '{block_filter}'" if block_filter.strip() else ""
        raise RuntimeError(f"No linear layer matches the LoRA target modules ({', '.join(patterns)}){detail}")
    spec = AdapterSpec.of(adapter)
    model.requires_grad_(False)
    trainable: list[nn.Parameter] = []
    for name in names:
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        wrapped = spec.build(getattr(parent, leaf), rank, alpha, device)
        setattr(parent, leaf, wrapped)
        trainable += wrapped.trainable()
    return trainable


def lora_state_dict(model: nn.Module, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, AdapterLinear):
            state.update(module.state(PREFIX + name, dtype))
    for name, module in _extras(model):
        state.update(module.adapter_state(PREFIX + name, dtype))
    return state


def save_lora(model: nn.Module, path: Path, metadata: dict[str, str] | None = None) -> int:
    from safetensors.torch import save_file

    state = lora_state_dict(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(path), metadata={**(metadata or {}), **getattr(model, "_latentflow_metadata", {})})
    return len(state)


def load_lora(model: nn.Module, path: Path) -> int:
    """Load saved weights into a model that already has matching LoRA layers (resume / warm start)."""
    return _load_lora(model, path, resize=False)[0]


def resume_lora(model: nn.Module, path: Path) -> tuple[int, int]:
    """Load a checkpoint, resizing rank-bearing layers, and report how many were changed."""
    return _load_lora(model, path, resize=True)


def _load_lora(model: nn.Module, path: Path, *, resize: bool) -> tuple[int, int]:
    from safetensors.torch import load_file
    from latentflow.models.common.adapters.resize import resize_adapter

    state = load_file(str(path))
    loaded = changed = 0
    remaining = set(state) if resize else set()
    for name, module in model.named_modules():
        if isinstance(module, AdapterLinear):
            try:
                stem = PREFIX + name
                fitted = None
                if resize:
                    saved = {key[len(stem) + 1:]: value for key, value in state.items() if key.startswith(stem + ".")}
                    remaining.difference_update(f"{stem}.{key}" for key in saved)
                    fitted = resize_adapter(module, saved)
                if fitted is None:
                    module.load(stem, state)
                else:
                    module.load(stem, {f"{stem}.{key}": value for key, value in fitted.items()})
                    changed += 1
            except (RuntimeError, KeyError) as exc:
                raise RuntimeError(f"{path.name}: {exc}") from exc
            loaded += 1
    for name, module in _extras(model):
        try:
            remaining.difference_update(module.load_adapter_state(PREFIX + name, state))
        except (RuntimeError, KeyError) as exc:
            raise RuntimeError(f"{path.name}: {exc}") from exc
    if remaining or (resize and not loaded):
        raise RuntimeError(f"Checkpoint target modules differ from the current workflow: {sorted(remaining)[:4]}")
    return loaded, changed
