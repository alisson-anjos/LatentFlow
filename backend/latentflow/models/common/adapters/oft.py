"""Diagonal OFT (LyCORIS): rotate blocks of the layer's output with trained orthogonal matrices."""

from __future__ import annotations

import torch
from torch import nn

from latentflow.models.common.adapters.layer import AdapterLinear
from latentflow.models.common.adapters.lokr import split


class OFTLinear(AdapterLinear):
    saves_alpha = False  # in this format alpha would be a limit on the rotation; none is applied

    def __init__(self, base: nn.Linear, rank: int, alpha: float, block_size: int = 16, device: torch.device | None = None) -> None:
        super().__init__(base, rank, alpha, device)
        size, blocks = split(base.out_features, block_size if block_size > 0 else 16)
        self.oft_blocks = self.new(blocks, size, size)  # zero: the identity rotation

    def rotation_change(self) -> torch.Tensor:
        """``R - I`` per block, with ``R`` the Cayley transform of the skew part of the parameters."""
        skew = self.oft_blocks - self.oft_blocks.transpose(1, 2)
        identity = torch.eye(skew.shape[-1], device=skew.device)
        return (identity + skew) @ torch.linalg.inv(identity - skew) - identity

    def delta_weight(self) -> torch.Tensor:
        change = self.rotation_change()
        weight = self.base.weight.float()
        grouped = weight.reshape(change.shape[0], change.shape[1], weight.shape[1])
        return torch.einsum("knm,kni->kmi", change, grouped).reshape(weight.shape)

    def adapted(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        core = out.float() if self.base.bias is None else out.float() - self.base.bias.float()
        change = self.rotation_change()
        grouped = core.reshape(*core.shape[:-1], change.shape[0], change.shape[1])
        turned = torch.einsum("knm,...kn->...km", change, grouped).reshape(core.shape)
        return out + turned.to(out.dtype)

    def tensors(self) -> dict[str, str]:
        return {"oft_blocks": "oft_blocks"}
