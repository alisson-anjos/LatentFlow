"""Tensor names of autoencoder files that use the ``down_blocks`` / ``mid_block`` layout.

Only names (and the 1x1 convolution shape of the attention projections) differ from the layout of
``autoencoder.py``; files already in that layout pass through unchanged.
"""

from __future__ import annotations

import re

import torch

_LEVELS = 4
_ATTENTION = {"group_norm": "norm", "to_q": "q", "to_k": "k", "to_v": "v", "to_out.0": "proj_out"}
_RULES: tuple[tuple[str, str], ...] = (
    (r"^quant_conv\.", "encoder.quant_conv."),
    (r"^post_quant_conv\.", "decoder.post_quant_conv."),
    (r"\.conv_norm_out\.", ".norm_out."),
    (r"\.conv_shortcut\.", ".nin_shortcut."),
    (r"^encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.", r"encoder.down.\1.block.\2."),
    (r"^encoder\.down_blocks\.(\d+)\.downsamplers\.0\.", r"encoder.down.\1.downsample."),
)


def to_native_name(key: str) -> str:
    for pattern, replacement in _RULES:
        key = re.sub(pattern, replacement, key)
    key = re.sub(r"\.mid_block\.resnets\.(\d+)\.", lambda m: f".mid.block_{int(m[1]) + 1}.", key)
    for old, new in _ATTENTION.items():
        key = key.replace(f".mid_block.attentions.0.{old}.", f".mid.attn_1.{new}.")
    # decoder stages are listed from the smallest resolution, the native layout indexes by level
    key = re.sub(r"^decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.", lambda m: f"decoder.up.{_LEVELS - 1 - int(m[1])}.block.{m[2]}.", key)
    key = re.sub(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.", lambda m: f"decoder.up.{_LEVELS - 1 - int(m[1])}.upsample.", key)
    return key


def to_native(key: str, tensor: torch.Tensor) -> tuple[str, torch.Tensor]:
    name = to_native_name(key)
    if ".mid.attn_1." in name and name.endswith(".weight") and tensor.ndim == 2:
        tensor = tensor[:, :, None, None]
    return name, tensor
