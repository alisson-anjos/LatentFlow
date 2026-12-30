"""Adapters between the model plugin registry and the training loop."""

from __future__ import annotations

import gc
from typing import Any


def make_hook(family: str):
    async def hook(*, session: Any, plan: Any, dit_node: Any, max_steps: int, lr: float, loss_formula: str,
                   emit_log: Any, broadcast: Any) -> bool:
        import torch

        from latentflow.training.backends import backend_class
        from latentflow.training.dmd2 import dmd2_node
        from latentflow.training.trainer import TrainingRun

        kind = TrainingRun
        if dmd2_node(plan) is not None:
            from latentflow.training.dmd2.run import Dmd2Run as kind

        run = kind(backend_class(family), session, plan, dict(dit_node.params),
                   max_steps, lr, loss_formula, emit_log, broadcast)
        try:
            await run.run()
        finally:
            del run
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return True

    return hook
