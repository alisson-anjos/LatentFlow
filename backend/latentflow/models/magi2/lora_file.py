"""LoRA files as the MAGI-2 ComfyUI node reads them.

``<module>.lora_A`` [rank, in] and ``<module>.lora_B`` [out, rank]; a module with one weight per modality has both
stacked, [3, rank, in] and [3, out, rank]. Rank and alpha are in the metadata.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from latentflow.models.common.adapters.lora import LoRALinear
from latentflow.models.magi2.transformer import GroupedLinear


def _modules(model: nn.Module) -> dict[str, list[LoRALinear | None]]:
    """Module name in the file -> its adapters, one per modality (None: that one is not trained)."""
    found = {}
    for path, module in model.named_modules():
        if isinstance(module, GroupedLinear):
            layers = [getattr(module, name) for name in module.names()]
            layers = [layer if isinstance(layer, LoRALinear) else None for layer in layers]
            if any(layers):
                found[path] = layers
    return found


def lora_tensors(model: nn.Module, dtype: torch.dtype = torch.bfloat16) -> dict[str, Tensor]:
    state: dict[str, Tensor] = {}
    modules = _modules(model)
    parts = {path: [(p.lora_down.detach(), p.lora_up.detach()) if p else None for p in layers] for path, layers in modules.items()}
    active = {path for path, pairs in parts.items() if any(pair and bool(pair[1].any()) for pair in pairs)}
    for path, pairs in parts.items():
        if active and path not in active:  # it never learned: it would do nothing
            continue
        like = next(pair for pair in pairs if pair)
        filled = [pair or (torch.zeros_like(like[0]), torch.zeros_like(like[1])) for pair in pairs]
        for key, side in (("lora_A", 0), ("lora_B", 1)):
            weights = [pair[side].to(dtype).cpu() for pair in filled]
            state[f"{path}.{key}"] = (weights[0] if len(weights) == 1 else torch.stack(weights)).contiguous()
    return state


def save(model: nn.Module, path: Path, rank: int, alpha: float, metadata: dict[str, str]) -> int:
    from safetensors.torch import save_file

    state = lora_tensors(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(path), metadata={**metadata, "lora_rank": str(rank), "lora_alpha": str(alpha)})
    return len(state)


@torch.no_grad()
def load(model: nn.Module, path: Path) -> tuple[int, int]:
    """Fill the adapters of the model from a file. Returns (modules filled, modules that the file does not have).
    A file part that has no place in the model is an error: the training would silently drop it."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), framework="pt") as handle:
        metadata = handle.metadata() or {}
    state, modules = load_file(str(path)), _modules(model)
    names = {key.rpartition(".")[0] for key in state if key.endswith(".lora_A")}
    if not names:
        raise RuntimeError(f"{path.name} is not a MAGI-2 LoRA (no '.lora_A' weights).")
    homeless = sorted(names - set(modules))
    if homeless:
        raise RuntimeError(f"{path.name} changes {len(homeless)} modules that this workflow has no adapter for, such as "
                           f"{homeless[0]}. Add them to Target Modules and Target Blocks of the LoRA node.")
    for name in names:
        layers = modules[name]
        down, up = state[f"{name}.lora_A"].float(), state[f"{name}.lora_B"].float()
        rank = down.shape[-2]
        own = state.get(f"{name}.alpha")
        alpha = float(own) if own is not None else float(metadata.get("lora_alpha", rank))
        for index, layer in enumerate(layers):
            if layer is None:
                raise RuntimeError(f"{path.name}: the adapter of {name} must cover every modality.")
            a, b = (down, up) if len(layers) == 1 else (down[index], up[index])
            if rank > layer.rank or a.shape[1] != layer.lora_down.shape[1] or b.shape[0] != layer.lora_up.shape[0]:
                raise RuntimeError(f"{path.name}: {name} has rank {rank} and shape {[b.shape[0], a.shape[1]]}; this workflow has "
                                   f"rank {layer.rank} and shape {[layer.lora_up.shape[0], layer.lora_down.shape[1]]}.")
            # a smaller rank fits into a larger one: the other rows keep their random start and a zero effect
            layer.lora_down[:rank] = a.to(layer.lora_down.device)
            layer.lora_up.zero_()
            layer.lora_up[:, :rank] = b.to(layer.lora_up.device) * (alpha / rank / layer.scale)
    return len(names), len(set(modules) - names)
