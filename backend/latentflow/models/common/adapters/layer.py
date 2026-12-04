"""A frozen linear layer plus a trainable change to its weight: what every adapter algorithm shares."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class AdapterLinear(nn.Module):
    """Subclasses create their parameters, describe the weight change and name it as ComfyUI reads it."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, device: torch.device | None = None) -> None:
        super().__init__()
        self.base = base
        self.enabled = True
        base.requires_grad_(False)
        # with block swapping the base weight may sit on the CPU while the adapter belongs on the GPU
        if device is None:
            ref = getattr(base, "stored", None)
            device = ref.device if isinstance(ref, torch.Tensor) else base.weight.device
        self.device = device
        self.rank, self.alpha = rank, float(alpha)
        self.dora_scale: nn.Parameter | None = None

    def new(self, *shape: int) -> nn.Parameter:
        return nn.Parameter(torch.zeros(*shape, device=self.device, dtype=torch.float32))

    def decompose_weight(self) -> None:
        """Train the length of every input column apart from the direction (DoRA, and DoHa or DoKr alike)."""
        self.dora_scale = nn.Parameter(self.base.weight.detach().float().norm(dim=0, keepdim=True).to(self.device))

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    def delta_weight(self) -> torch.Tensor:
        """The change of the weight, ``(out, in)``, scale included."""
        raise NotImplementedError

    def delta_output(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.delta_weight().t()

    def adapted(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.delta_output(x.float()).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return self.base(x)
        if self.dora_scale is None:
            return self.adapted(x)
        weight = self.base.weight.float() + self.delta_weight()
        weight = weight * (self.dora_scale / weight.norm(dim=0, keepdim=True).clamp_min(1e-8))
        bias = None if self.base.bias is None else self.base.bias.float()
        return F.linear(x.float(), weight, bias).to(x.dtype)

    def trainable(self) -> list[nn.Parameter]:
        own = [p for name, p in self.named_parameters(recurse=False)]
        return [p for p in own if p is not self.dora_scale] + ([self.dora_scale] if self.dora_scale is not None else [])

    # ---- files ---------------------------------------------------------------------------------------------
    def tensors(self) -> dict[str, str]:
        """File key suffix -> parameter name."""
        raise NotImplementedError

    saves_alpha = True

    def state(self, key: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        named = dict(self.tensors())
        if self.dora_scale is not None:
            named["dora_scale"] = "dora_scale"
        out = {f"{key}.{suffix}": getattr(self, name).detach().to(dtype).cpu().contiguous() for suffix, name in named.items()}
        if self.saves_alpha:
            out[f"{key}.alpha"] = torch.tensor(self.alpha)
        return out

    @torch.no_grad()
    def load(self, key: str, state: dict[str, torch.Tensor]) -> None:
        named = dict(self.tensors())
        if self.dora_scale is not None:
            named["dora_scale"] = "dora_scale"
        for suffix, name in named.items():
            stored = state.get(f"{key}.{suffix}")
            if stored is None:
                raise RuntimeError(f"no '{suffix}' weights for layer '{key}' (another adapter type or rank?)")
            parameter = getattr(self, name)
            if stored.shape != parameter.shape:
                raise RuntimeError(f"'{key}.{suffix}' has shape {list(stored.shape)}; expected {list(parameter.shape)}")
            parameter.copy_(stored)
