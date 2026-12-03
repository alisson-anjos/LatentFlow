"""Linear layers that keep their 4 bit weights in memory and expand them for each product."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.models.common.comfy_files import decode_nvfp4

#: stored tensor name -> buffer name
LEAVES = {"weight": "packed", "weight_scale": "blocks", "weight_scale_2": "scale", "pre_quant_scale": "smoothing"}


def _up(value: int, step: int) -> int:
    return -(-value // step) * step


class NVFP4Linear(nn.Linear):
    """For frozen layers only (text encoders): about a quarter of the memory of bfloat16."""

    def __init__(self, in_features: int, out_features: int, bias: bool, smoothed: bool = False) -> None:
        nn.Module.__init__(self)
        self.in_features, self.out_features = in_features, out_features
        rows, columns = _up(out_features, 16), _up(in_features, 16)
        self.register_buffer("packed", torch.empty(rows, columns // 2, dtype=torch.uint8))
        # block scales are stored in the tiled order, in tiles of 128 rows by 4 blocks
        self.register_buffer("blocks", torch.empty(_up(rows, 128), _up(columns // 16, 4), dtype=torch.float8_e4m3fn))
        self.register_buffer("scale", torch.empty(()))
        # AWQ checkpoints scale some layers' inputs before the product
        self.register_buffer("smoothing", torch.empty(in_features, dtype=torch.bfloat16) if smoothed else None)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @property
    def weight(self) -> Tensor:
        # stored in whole blocks of 16, so the expansion may be a little larger than the layer
        weight = decode_nvfp4(self.packed, self.blocks, self.scale)[: self.out_features, : self.in_features]
        return weight if self.smoothing is None else weight * self.smoothing.float()[None, :]

    def forward(self, x: Tensor) -> Tensor:
        weight = decode_nvfp4(self.packed, self.blocks, self.scale)[: self.out_features, : self.in_features]
        if self.smoothing is not None:
            x = x * self.smoothing.to(x.dtype)
        return F.linear(x, weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


def use_nvfp4_layers(model: nn.Module, names: set[str], smoothed: set[str] = frozenset()) -> nn.Module:
    for name in names:
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        old = getattr(parent, leaf)
        setattr(parent, leaf, NVFP4Linear(old.in_features, old.out_features, old.bias is not None, name in smoothed))
    return model
