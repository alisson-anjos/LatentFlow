"""BOFT: the weight change is a butterfly-structured orthogonal matrix times a low rank pair."""

from __future__ import annotations

import math

import torch
from torch import nn

from latentflow.models.common.adapters.layer import AdapterLinear


def butterfly_block(size: int) -> int:
    """The largest power of two that divides ``size``: the side of one butterfly block."""
    block = 1
    while size % (block * 2) == 0:
        block *= 2
    return block


class BOFTLinear(AdapterLinear):
    """Keeps the change of the weight orthogonal, with a butterfly structure.

    The change is ``B P Q``: ``B`` orthogonal, built from the parameters on the fly, ``P`` and ``Q`` a low
    rank pair. The orthogonality is what keeps the length of the model's features the way OFT does, and the
    butterfly structure (a Kronecker product of 2x2 rotations, one per level) is what keeps the file small:
    a block of ``s`` rows is described by ``log2(s)`` rotations instead of ``s * s`` numbers.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float, factor: int = -1,
                 device: torch.device | None = None) -> None:
        super().__init__(base, rank, alpha, device)
        out_features, in_features = base.out_features, base.in_features
        size = factor if factor > 0 else butterfly_block(out_features)
        if size < 2 or size > out_features or out_features % size:
            raise RuntimeError(
                f"BOFT needs a block size that is a power of two and divides the layer's output "
                f"({out_features}); got {size}."
            )
        self.block = size
        self.blocks = out_features // size
        self.levels = int(math.log2(size))
        self.boft_b = self.new(self.blocks, self.levels, 2, 2)  # zero: the identity rotation
        self.boft_p = self.new(out_features, rank)
        self.boft_q = self.new(rank, in_features)
        nn.init.kaiming_uniform_(self.boft_p, a=math.sqrt(5))

    def rotations(self) -> torch.Tensor:
        """One 2x2 rotation per level and block: the Cayley transform of the skew part of the parameters."""
        skew = self.boft_b - self.boft_b.transpose(-1, -2)
        eye = torch.eye(2, device=skew.device, dtype=skew.dtype)
        return (eye + skew) @ torch.linalg.inv(eye - skew)

    def butterfly(self) -> torch.Tensor:
        """The orthogonal matrix of each block: the Kronecker product of its levels of 2x2 rotations.

        The first level is the slowest one, so it mixes the rows that are furthest apart.
        """
        if self.levels == 0:
            return torch.eye(1, device=self.boft_b.device).expand(self.blocks, 1, 1)
        rotations = self.rotations()
        blocks = []
        for index in range(self.blocks):
            turn = rotations[index, self.levels - 1]
            for level in range(self.levels - 2, -1, -1):
                turn = torch.kron(rotations[index, level], turn)
            blocks.append(turn)
        return torch.stack(blocks)

    def delta_weight(self) -> torch.Tensor:
        change = self.boft_p @ self.boft_q
        rows = change.reshape(self.blocks, self.block, change.shape[1])
        turned = torch.einsum("kja,kam->kjm", self.butterfly(), rows)
        return turned.reshape(self.base.out_features, self.base.in_features) * self.scale

    def delta_output(self, x: torch.Tensor) -> torch.Tensor:
        """The same change applied to a batch of inputs, without building the weight."""
        turned = (x @ self.boft_q.t()) @ self.boft_p.t()
        rows = turned.reshape(*turned.shape[:-1], self.blocks, self.block)
        out = torch.einsum("kja,...ka->...kj", self.butterfly(), rows)
        return out.reshape(turned.shape) * self.scale

    def tensors(self) -> dict[str, str]:
        return {"boft_b": "boft_b", "boft_p": "boft_p", "boft_q": "boft_q"}
