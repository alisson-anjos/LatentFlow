"""Free VRAM: never while a run is active, drops what is kept between runs, and names what still holds memory."""

from __future__ import annotations

import gc

import pytest
import torch
from fastapi.testclient import TestClient

from latentflow import main
from latentflow.core import vram


def test_refused_while_a_run_is_active(monkeypatch) -> None:
    monkeypatch.setattr(type(main.trainer), "status", property(lambda self: "running"))
    assert TestClient(main.app).post("/api/system/free-vram").status_code == 409


def _idle(monkeypatch) -> None:
    # independent of runs other tests left behind in the shared trainer
    monkeypatch.setattr(type(main.trainer), "status", property(lambda self: "idle"))


def test_it_drops_what_is_kept_between_runs(monkeypatch) -> None:
    _idle(monkeypatch)
    dropped = []
    monkeypatch.setattr(main.trainer, "release_between_runs", lambda: dropped.append(True))
    body = TestClient(main.app).post("/api/system/free-vram")
    assert body.status_code == 200 and dropped == [True]
    assert {"before", "after", "freed_mb", "stuck", "holders"} <= set(body.json())


def test_live_stats_say_whether_the_studio_is_busy(monkeypatch) -> None:
    _idle(monkeypatch)
    assert TestClient(main.app).get("/api/system/live").json()["studio_busy"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_model_kept_alive_is_named_with_its_holder() -> None:
    class Keeper:
        pass

    keeper = Keeper()
    keeper.model = torch.nn.Linear(1024, 1024).cuda()  # 4 MB
    try:
        found = vram.holders()
        mine = [h for h in found if h["what"].endswith("Linear") and h["held_by"].endswith("Keeper.model")]
        assert mine and mine[0]["mb"] >= 4, found
    finally:
        del keeper
        gc.collect()
        torch.cuda.empty_cache()
