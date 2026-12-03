from __future__ import annotations

import torch

from latentflow.core.database import db_create_run, db_get_run_detail, db_insert_metric, init_db
from latentflow.engine.platos_key_engine import _compute_2d_alignment_scatter


def test_one_huge_channel_does_not_flatten_the_points() -> None:
    torch.manual_seed(0)
    states = torch.randn(80, 32)
    states[:, 3] *= 500.0
    points = _compute_2d_alignment_scatter(states, states + 0.01 * torch.randn_like(states), states, ["a prompt"])
    across = torch.tensor([p["tx"] for p in points]).std()
    up = torch.tensor([p["ty"] for p in points]).std()
    assert 0.5 < float(up / across) < 2.0
    assert all(abs(p[k]) <= 0.97 for p in points for k in ("tx", "ty", "bx", "by", "dx", "dy"))


def test_targets_stay_put_while_the_donor_moves() -> None:
    torch.manual_seed(1)
    target = torch.randn(60, 16)
    far = _compute_2d_alignment_scatter(target, target + 3.0 * torch.randn_like(target), target, ["p"])
    near = _compute_2d_alignment_scatter(target, target.clone(), target, ["p"])
    assert [(p["tx"], p["ty"]) for p in far] == [(p["tx"], p["ty"]) for p in near]


def test_alignment_points_are_kept_with_the_run() -> None:
    import uuid

    init_db()
    run = uuid.uuid4().hex[:10]
    db_create_run(run_id=run, tab_id="t", workflow_name="w", modality="text", status="running", target_node_id=None,
                  max_steps=1, summary={}, graph=None)
    db_insert_metric(run, step=1, loss=1.0, alignment_points=[{"label": "x", "tx": 0.1}])
    assert db_get_run_detail(run)["metrics"][0]["alignment_points"] == [{"label": "x", "tx": 0.1}]
