"""Combining the main loss with auxiliary terms (the Loss Mixer node)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
from torch import Tensor, nn

STRATEGIES = ("weighted_sum", "gradnorm_auto", "uncertainty_homoscedastic")


@dataclass
class MixerSettings:
    strategy: str = "weighted_sum"
    primary_weight: float = 1.0
    port_weights: dict[str, float] = field(default_factory=dict)  # aux node id -> weight of the port it feeds
    warmup: int = 0

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise RuntimeError(f"Unknown mixing strategy '{self.strategy}'. Available: {', '.join(STRATEGIES)}.")


class Mixer(nn.Module):
    def __init__(self, settings: MixerSettings, terms: Sequence[str]) -> None:
        super().__init__()
        self.settings = settings
        self.names = ["primary", *terms]
        learned = settings.strategy == "uncertainty_homoscedastic"
        self.log_variance = nn.Parameter(torch.zeros(len(self.names))) if learned else None

    def forward(self, primary: Tensor, terms: Sequence[tuple[str, Tensor, float]], step: int,
                prediction: Tensor) -> tuple[Tensor, dict[str, float]]:
        """``terms`` are (node id, raw value, node weight). Returns the total and each term's effective weight."""
        s = self.settings
        ramp = min(1.0, step / s.warmup) if s.warmup else 1.0
        values = [("primary", primary, s.primary_weight)]
        values += [(name, raw, weight * s.port_weights.get(name, 1.0) * ramp) for name, raw, weight in terms]
        if s.strategy == "gradnorm_auto" and terms and prediction.requires_grad:
            values = self._balanced(values, prediction)
        total = primary.new_zeros(())
        effective: dict[str, float] = {}
        for name, raw, weight in values:
            if self.log_variance is not None:
                variance = self.log_variance[self.names.index(name)]
                total = total + weight * torch.exp(-variance) * raw + 0.5 * variance
                weight = weight * float(torch.exp(-variance.detach()))
            else:
                total = total + weight * raw
            effective[name] = float(weight)
        return total, effective

    @staticmethod
    def _balanced(values: list[tuple[str, Tensor, float]], prediction: Tensor) -> list[tuple[str, Tensor, float]]:
        """Rescale auxiliary terms so their gradient on the prediction matches the main loss's, times their weight."""
        def norm(value: Tensor) -> Tensor:
            gradient = torch.autograd.grad(value, prediction, retain_graph=True, allow_unused=True)[0]
            return gradient.float().norm() if gradient is not None else value.new_zeros(())

        main = norm(values[0][1])
        out = [values[0]]
        for name, raw, weight in values[1:]:
            scale = (main / norm(raw).clamp(min=1e-12)).clamp(1e-3, 1e3).detach()
            out.append((name, raw, weight * float(scale)))
        return out


def settings_from(params: dict[str, Any], ports: dict[str, str]) -> MixerSettings:
    """``ports`` maps an auxiliary node id to the mixer input (loss_2 ... loss_4) it is plugged into."""
    defaults = {"loss_1": 1.0, "loss_2": 0.25, "loss_3": 0.15, "loss_4": 0.1}

    def weight(port: str) -> float:
        return float(params.get(f"weight_{port[-1]}", defaults.get(port, 1.0)))

    return MixerSettings(
        strategy=str(params.get("strategy", "weighted_sum")), primary_weight=weight("loss_1"),
        port_weights={node: weight(port) for node, port in ports.items()},
        warmup=int(params.get("aux_warmup_steps", 0) or 0))
