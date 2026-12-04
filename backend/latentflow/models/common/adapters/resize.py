"""Rebase the saved factors of a linear adapter onto its configured rank."""

from __future__ import annotations

import math

import torch

from latentflow.models.common.adapters.layer import AdapterLinear
from latentflow.models.common.adapters.lokr import LoKrLinear


def _fit_pair(left: torch.Tensor, right: torch.Tensor, new_left: torch.Tensor, new_right: torch.Tensor,
              scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    rank = left.shape[1]
    target = new_left.shape[1]
    if (left.shape[0] != new_left.shape[0] or right.shape[1] != new_right.shape[1]
            or right.shape[0] != rank):
        raise RuntimeError("Adapter input or output width changed.")
    if target < rank:
        ql, rl = torch.linalg.qr(left.float())
        qr, rr = torch.linalg.qr(right.float().T)
        u, s, vh = torch.linalg.svd(rl @ rr.T, full_matrices=False)
        root = s[:target].sqrt()
        left, right = (ql @ u[:, :target]) * root, root[:, None] * (vh[:target] @ qr.T)
    kept = min(left.shape[1], target)
    a = left.new_zeros(new_left.shape, dtype=torch.float32)
    b = right.new_empty(new_right.shape, dtype=torch.float32)
    b.uniform_(-1 / math.sqrt(b.shape[1]), 1 / math.sqrt(b.shape[1]))
    a[:, :kept] = left[:, :kept].float() * scale
    b[:kept] = right[:kept].float()
    return a, b


def resize_adapter(module: AdapterLinear, saved: dict[str, torch.Tensor]) -> dict[str, torch.Tensor] | None:
    """Return adapted tensors when rank or scale changed, or None for an exact load."""
    expected = module.tensors()
    active = set(saved) - {"alpha", "dora_scale"}
    if ("dora_scale" in saved) != (module.dora_scale is not None):
        raise RuntimeError("Weight decomposition changed. Use the same adapter type as the checkpoint.")
    layouts = (
        (("lora_up.weight", "lora_down.weight"),),
        (("hada_w1_a", "hada_w1_b"), ("hada_w2_a", "hada_w2_b")),
        (("a1.weight", "a2.weight"), ("b1.weight", "b2.weight")),
    )
    groups = next((pairs for pairs in layouts if pairs[0][0] in expected), ())
    if not isinstance(module, LoKrLinear) and active != set(expected):
        raise RuntimeError("Adapter tensor keys changed. Use the same adapter type as the checkpoint.")

    if isinstance(module, LoKrLinear):
        names = ("lokr_w1", "lokr_w2")
        source_keys = {key for name in names
                       for key in ((name,) if name in saved else (f"{name}_a", f"{name}_b"))}
        if source_keys != active:
            raise RuntimeError("Checkpoint does not contain two compatible LoKr factors.")
        source_ranks = [saved[f"{name}_a"].shape[1] for name in names if f"{name}_a" in saved]
    elif groups:
        source_ranks = [saved[left].shape[1] for left, _ in groups]
    else:  # OFT and full differences have no LoRA rank axis.
        return None

    if len(set(source_ranks)) > 1:
        raise RuntimeError("This checkpoint contains inconsistent factor ranks within one adapter layer.")
    old_rank = source_ranks[0] if source_ranks else None
    old_scale = float(saved.get("alpha", old_rank)) / old_rank if old_rank else 1.0
    if active == set(expected) and all(saved[key].shape == getattr(module, attr).shape for key, attr in expected.items()) and old_scale == module.scale:
        return None
    if module.scale == 0:
        if old_scale != 0:
            raise RuntimeError("Cannot preserve nonzero adapter weights with alpha set to zero.")
        ratio = 1.0
    else:
        ratio = old_scale / module.scale

    converted = {"dora_scale": saved["dora_scale"]} if "dora_scale" in saved else {}
    if isinstance(module, LoKrLinear):
        for index, name in enumerate(names):
            left, right = f"{name}_a", f"{name}_b"
            dense = saved.get(name)
            scale = ratio if index == 0 else 1.0
            if name in expected:
                value = dense.float() if dense is not None else saved[left].float() @ saved[right].float()
                if value.shape != getattr(module, name).shape:
                    raise RuntimeError("LoKr factor layout changed. Keep the same Factor setting.")
                converted[name] = value * scale
            else:
                if dense is not None:
                    u, s, vh = torch.linalg.svd(dense.float(), full_matrices=False)
                    root = s.sqrt()
                    a, b = u * root, root[:, None] * vh
                else:
                    a, b = saved[left], saved[right]
                converted[left], converted[right] = _fit_pair(a, b, getattr(module, left), getattr(module, right), scale)
    else:
        for index, (left, right) in enumerate(groups):
            # GLoRA adds its two products. LoHa multiplies them, so scale only one.
            scale = ratio if index == 0 or left == "b1.weight" else 1.0
            converted[left], converted[right] = _fit_pair(saved[left], saved[right],
                                                         getattr(module, expected[left]), getattr(module, expected[right]), scale)
    return converted
