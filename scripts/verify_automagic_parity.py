"""Run LatentFlow's Automagic 2/3/4 beside the ai-toolkit originals on identical gradients (fp32).

    python ../scripts/verify_automagic_parity.py --reference /folder/with/automagic2.py,automagic3.py,automagic4.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from latentflow.engine.fused_optimizers import Automagic2, Automagic3, Automagic4  # noqa: E402


def reference(folder: Path, name: str):
    for package in ("toolkit", "toolkit.optimizers"):
        sys.modules.setdefault(package, types.ModuleType(package))
    full = f"toolkit.optimizers.{name}"
    spec = importlib.util.spec_from_file_location(full, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


def trajectory(factory, steps: int) -> tuple[list[torch.Tensor], float]:
    torch.manual_seed(0)
    params = [torch.nn.Parameter(torch.randn(24, 16)), torch.nn.Parameter(torch.randn(40)), torch.nn.Parameter(torch.randn(3, 5, 7))]
    optimizer = factory(params)
    generator = torch.Generator().manual_seed(7)
    for step in range(steps):
        # a gradient with a persistent part (trend) and noise, so both kinds of vote occur
        loss = sum(((p - 0.3) * p.detach().sign()).sum() * 0.5 + (p * torch.randn(p.shape, generator=generator)).sum() for p in params)
        loss.backward()
        optimizer.step()
    rate = float(next(iter(optimizer.state.values()))["lr"])
    return [p.detach().clone() for p in params], rate


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    failures = 0
    for number, ours in ((2, Automagic2), (3, Automagic3), (4, Automagic4)):
        theirs = getattr(reference(args.reference, f"automagic{number}"), f"Automagic{number}")
        options = {"lr": 1e-4, "weight_decay": 0.01}
        mine, my_rate = trajectory(lambda p: ours(p, **options), 60)
        expected, their_rate = trajectory(lambda p: theirs(p, **options), 60)
        error = max(((a - b).abs().max().item() for a, b in zip(mine, expected)))
        passed = error < 1e-6 and abs(my_rate - their_rate) <= 1e-6 * their_rate
        failures += not passed
        print(f"{'PASS' if passed else 'FAIL'} Automagic{number}: max weight difference {error:.2e} | lr {my_rate:.6e} vs {their_rate:.6e}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
