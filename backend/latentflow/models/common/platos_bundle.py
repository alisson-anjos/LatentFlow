"""Unified Plato's Key tensors understood by ComfyUI-H3-Text-Encoders."""

import math
from pathlib import Path

import torch
from safetensors.torch import save_file


def adapter_tensors(pairs, prefix, rank, alpha):
    if not pairs or rank < 1 or not math.isfinite(alpha):
        raise ValueError(f"{prefix} requires adapter pairs, positive rank and finite alpha.")
    tensors = {}
    for name, (down, up) in pairs.items():
        if not name or down.ndim != 2 or up.ndim != 2 or down.shape[0] != rank or up.shape[1] != rank:
            raise ValueError(f"Invalid adapter dimensions for {name}.")
        for suffix, tensor in (("lora_A", down), ("lora_B", up)):
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite adapter: {name}.{suffix}")
            tensors[f"{prefix}.{name}.{suffix}"] = tensor.detach().cpu().contiguous()
    return tensors


def save_bundle(key, path: Path, *, text_pairs, text_rank, text_alpha, vision_key=None,
                vision_pairs=None, vision_rank=16, vision_alpha=16, extra_tensors=None):
    """Export existing trained tensors; this function does not train or fabricate adapters.

    Pair names must match the donor's module names as used by the target loader.
    Vision projection scale is merged because the ComfyUI vision loader reads no scale tensor.
    """
    if vision_pairs and vision_key is None:
        raise ValueError("A vision adapter requires its calibrated vision projection.")
    tensors = {"R": key.R, "scale": key.scale, "donor_mean": key.donor_mean, "target_mean": key.target_mean}
    if extra_tensors:
        tensors.update(extra_tensors)
    if not text_pairs and not vision_pairs:
        raise ValueError("A Plato's Key bundle requires text or vision adapter weights.")
    metadata = dict(key.metadata)
    if text_pairs:
        tensors.update(adapter_tensors(text_pairs, "te_lora", text_rank, text_alpha))
        metadata.update(has_te_lora="true", lora_rank=str(text_rank), lora_alpha=str(text_alpha))
    if vision_key is not None:
        if vision_key.R.shape[1] != key.R.shape[1]:
            raise ValueError("Text and vision projections must target the same hidden dimension.")
        tensors.update({"vision_R": vision_key.R * vision_key.scale.to(vision_key.R),
                        "vision_donor_mean": vision_key.donor_mean, "vision_target_mean": vision_key.target_mean})
        metadata["has_vision_projection"] = "true"
        metadata.update({name: value for name, value in vision_key.metadata.items() if name.startswith("vision_")})
    if vision_pairs:
        tensors.update(adapter_tensors(vision_pairs, "vis_lora", vision_rank, vision_alpha))
        metadata.update(has_vis_lora="true", vis_lora_rank=str(vision_rank), vis_lora_alpha=str(vision_alpha))
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()}, str(path), metadata=metadata)
    return path
