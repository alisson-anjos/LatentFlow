"""CPU synthetic unit tests for Plato's Key v2 — Span-Flow Transformer Connector."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open

from latentflow.training.platos_spanflow import (
    SpanFlowTransformer,
    pair_with_span_pos,
    train_spanflow_on_aligned_data,
)


def test_pair_with_span_pos_produces_distinct_subword_positions() -> None:
    # Donor merges "pessoal" into 1 token [0, 7]; target splits into ["pess" (0,4), "oal" (4,7)]
    x_donor = torch.ones((1, 8))
    y_target = torch.randn((2, 4))
    x_res, pos, y_out, valid, _, _ = pair_with_span_pos(
        x_donor, [(0, 7)], y_target, [(0, 4), (4, 7)], "pessoal"
    )
    assert x_res.shape == (2, 8)
    assert valid.all()
    assert abs(pos[0, 0].item() - 0.0) < 1e-5
    assert abs(pos[0, 1].item() - (4.0 / 7.0)) < 1e-5
    assert abs(pos[1, 0].item() - (4.0 / 7.0)) < 1e-5
    assert abs(pos[1, 1].item() - 1.0) < 1e-5
    assert not torch.allclose(pos[0], pos[1])


def test_spanflow_transformer_zero_init_and_end_to_end_training(tmp_path: Path) -> None:
    torch.manual_seed(0)
    mod = SpanFlowTransformer(d_in=16, d_out=8, hidden=32, n_heads=4)
    out0 = mod(torch.randn(2, 6, 16), torch.zeros(2, 6, 3))
    assert torch.allclose(out0, torch.zeros_like(out0), atol=1e-7)

    # Synthetic non-linear target with token-0 sink outlier
    w_true = torch.randn(16, 8)
    fit_data, val_data = [], []
    for i in range(16):
        x = torch.randn(6, 16, dtype=torch.bfloat16)
        pos = torch.tensor([[0.0, 1.0, 1.0]] * 6)
        y = (x.float() @ w_true + 0.2 * torch.sin(x.float()[:, :8])).to(torch.bfloat16)
        valid = torch.ones(6, dtype=torch.bool)
        speech = torch.tensor([False, True, True, True, False, False])
        ref = torch.zeros(6, dtype=torch.bool)
        (fit_data if i < 12 else val_data).append((x, pos, y, valid, speech, ref))

    out_file = tmp_path / "spanflow_test.safetensors"
    meta = train_spanflow_on_aligned_data(
        fit_data, val_data, out_file,
        device=torch.device("cpu"),
        metadata={"donor_model": "synthetic", "target_model": "synthetic", "donor_layers": "[0]"},
        steps=10, batch_size=4, hidden=32, n_heads=4, lr=1e-3, ridge_lambda=1.0, validate_every=5,
    )
    assert out_file.is_file()
    assert meta["variant"] == "spanflow_v2"
    assert meta["spanflow_arch"] == "v21_transformer"
    with safe_open(str(out_file), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        assert {"R", "scale", "donor_mean", "target_mean", "spanflow.W_std", "spanflow.qkv.weight", "spanflow.out_proj.weight"} <= keys
