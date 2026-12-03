from __future__ import annotations

import asyncio
import threading
import time

import pytest
import torch
from torch import nn

from latentflow.core import cancel


def test_a_forward_stops_in_a_worker_thread_and_is_not_swallowed() -> None:
    event = threading.Event()

    def work() -> str:
        model = nn.Linear(4, 4)
        try:
            for _ in range(10_000):
                model(torch.zeros(1, 4))
                time.sleep(0.001)
        except Exception:
            return "swallowed"
        return "finished"

    async def run() -> None:
        with cancel.scope(event):
            asyncio.get_running_loop().call_later(0.2, event.set)
            await asyncio.to_thread(work)

    started = time.perf_counter()
    with pytest.raises(cancel.RunStopped):
        asyncio.run(run())
    assert time.perf_counter() - started < 3
    nn.Linear(4, 4)(torch.zeros(1, 4))  # outside a run nothing is interrupted


def test_a_blocking_call_is_left_at_once() -> None:
    event = threading.Event()
    threading.Timer(0.3, event.set).start()
    started = time.perf_counter()
    with cancel.scope(event), pytest.raises(cancel.RunStopped):
        cancel.run_interruptible(lambda: time.sleep(5))
    assert time.perf_counter() - started < 2
    assert cancel.run_interruptible(lambda: 7) == 7
