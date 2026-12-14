"""Translate ComfyUI's Qwen-Image 2.1 RGBA VAE names to the native image layout."""

import re

from torch import Tensor

_STAGE = re.compile(r"^(encoder|decoder)\.(down|up)samples\.(\d+)\.\2samples\.(\d+)\.")
_RESIDUAL = {"0": "norm1", "2": "conv1", "3": "norm2", "6": "conv2"}


def _stage(match: re.Match[str]) -> str:
    branch, direction, stage, index = match.groups()
    sampler = "2" if direction == "down" else "3"
    component = f"{direction}sampler" if index == sampler else f"resnets.{index}"
    return f"{branch}.{direction}_blocks.{stage}.{component}."


def vae_tensor(name: str, tensor: Tensor) -> tuple[str, Tensor]:
    """Accept both checkpoint dialects. Only remove singleton temporal kernels."""
    if name.startswith(("conv1.", "conv2.")):
        name = ("quant_conv." if name.startswith("conv1.") else "post_quant_conv.") + name.split(".", 1)[1]
    elif name.startswith(("encoder.", "decoder.")):
        branch, rest = name.split(".", 1)
        for old, new in (("conv1.", "conv_in."), ("head.0.", "norm_out."), ("head.2.", "conv_out."),
                         ("middle.0.", "mid_block.resnets.0."), ("middle.1.", "mid_block.attentions.0."),
                         ("middle.2.", "mid_block.resnets.1.")):
            if rest.startswith(old):
                name = branch + "." + new + rest[len(old):]
                break
        name = _STAGE.sub(_stage, name)
        name = re.sub(r"\.residual\.([0236])\.", lambda m: f".{_RESIDUAL[m[1]]}.", name)
        name = name.replace(".shortcut.", ".conv_shortcut.")
    if name.endswith(".weight") and tensor.ndim == 5 and tensor.shape[2] == 1:
        tensor = tensor.squeeze(2)
    return name, tensor
