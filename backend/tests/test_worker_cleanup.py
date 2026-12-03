from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.utils.checkpoint import checkpoint

from latentflow.execution.core import in_thread


def _fails() -> None:
    def block(x):
        y = x * 2
        raise MemoryError("out of memory")

    checkpoint(block, torch.ones(3, requires_grad=True), use_reentrant=False)


def _trains() -> float:
    x = torch.ones(3, requires_grad=True)
    checkpoint(lambda v: v.sin().exp() * v, x, use_reentrant=False).sum().backward()
    return float(x.grad.sum())


def test_a_failed_checkpoint_does_not_spoil_the_worker_thread() -> None:
    async def scenario() -> tuple[float, float]:
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        before = await in_thread(_trains)
        try:
            await in_thread(_fails)
        except MemoryError as exc:
            kept = exc  # like the run keeping its error
        return before, await in_thread(_trains)

    before, after = asyncio.run(scenario())
    assert after == before
