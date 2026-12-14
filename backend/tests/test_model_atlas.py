import json

from torch import nn

from latentflow.training.diagnostics import BlockGradients
from latentflow.training.model_atlas import inspect_model


def test_snapshot_tracks_real_indices_and_deduplicates_shared_parameters():
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Linear(2, 2).requires_grad_(False), nn.Linear(2, 2)])
    model.output = model.blocks[1]
    tracker = BlockGradients(model)
    rows = json.loads(json.dumps(inspect_model(model, tracker.names)))
    assert rows[0]["total"] == 12
    assert rows[0]["trainable"] == 6
    assert rows[2]["gradient"] is None
    assert rows[3]["gradient"] == 0
    assert rows[3]["tensors"][0]["shape"] == [2, 2]
    assert len(rows) == 4


def test_combined_norm_is_not_reported_for_individual_modules():
    model = nn.Module()
    for name in ("left", "right"):
        branch = nn.Module()
        branch.layers = nn.ModuleList([nn.Linear(2, 1)])
        model.add_module(name, branch)
    tracker = BlockGradients(model)
    assert tracker.names == ["layers.0"]
    assert all(row["gradient"] is None for row in inspect_model(model, tracker.names))


def test_atlas_is_session_scoped_and_excluded_from_normal_snapshots(monkeypatch):
    import asyncio

    import pytest
    from fastapi import HTTPException

    from latentflow import main
    from latentflow.engine.runner import RunSession

    session = RunSession("tab", "run", "Training", "image")
    monkeypatch.setattr(main.trainer, "_sessions", {"tab": session})
    with pytest.raises(HTTPException) as unavailable:
        asyncio.run(main.get_model_atlas("run"))
    assert unavailable.value.status_code == 404
    session.model_atlas = inspect_model(nn.Linear(4, 2), [])
    assert asyncio.run(main.get_model_atlas("run")) == session.model_atlas
    assert "model_atlas" not in session.to_snapshot()
    with pytest.raises(HTTPException) as stale:
        asyncio.run(main.get_model_atlas("previous"))
    assert stale.value.status_code == 404


def test_packed_weight_counts_logical_dimensions_without_unpacking():
    from latentflow.models.common.nvfp4 import NVFP4Linear

    model = NVFP4Linear(13, 17, False)
    row, = inspect_model(model, [])
    assert row["total"] == 13*17 and row["trainable"] == 0
    assert row["tensors"][0]["dtype"] == "nvfp4"
