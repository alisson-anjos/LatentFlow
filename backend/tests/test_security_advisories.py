"""Regression tests for GHSA-6w7g-969p-jqm3 (LR formula AST allowlist) and
GHSA-cm9m-v2c9-mxr6 (dataset preview path containment)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from latentflow.api import dataset_media
from latentflow.engine.lr_schedule import _check_lr_formula, compute_scheduled_lr
from latentflow.main import app


def test_lr_formula_allows_valid_arithmetic_and_math():
    expr = "lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + cos(pi * p)))"
    _check_lr_formula(expr)
    val = compute_scheduled_lr(1e-4, 50, 100, {"schedule_type": "custom_formula", "custom_lr_formula": expr})
    assert math.isclose(val, 5.5e-5, rel_tol=1e-6)


@pytest.mark.parametrize(
    "bad_expr",
    [
        "lr * (().__class__.__base__.__subclasses__().__len__() > 0)",
        "__import__('os').system('echo pwn')",
        "(lambda: 1)()",
        "[x for x in (1, 2)]",
        "9**9**9",
        "lr * (2 ** 100)",
        "pow(9, 999999)",
        "lr * (1).__class__",
        "sin(p, x=1)",
    ],
)
def test_lr_formula_rejects_code_execution_and_dos(bad_expr: str):
    if bad_expr == "pow(9, 999999)":
        # AST allows pow() call; bounded _safe_pow must reject exponent > 16 at eval time and fall back to cosine
        val = compute_scheduled_lr(1e-4, 50, 100, {"schedule_type": "custom_formula", "custom_lr_formula": bad_expr})
        cosine = compute_scheduled_lr(1e-4, 50, 100, {"schedule_type": "cosine"})
        assert math.isclose(val, cosine, rel_tol=1e-6)
        return
    with pytest.raises(ValueError):
        _check_lr_formula(bad_expr)
    # compute_scheduled_lr must safely fall back to cosine instead of executing
    val = compute_scheduled_lr(1e-4, 50, 100, {"schedule_type": "custom_formula", "custom_lr_formula": bad_expr})
    cosine = compute_scheduled_lr(1e-4, 50, 100, {"schedule_type": "cosine"})
    assert math.isclose(val, cosine, rel_tol=1e-6)


def test_dataset_media_blocks_paths_outside_allowed_roots(tmp_path: Path, monkeypatch):
    ws = tmp_path / "workspace"
    ds = tmp_path / "datasets"
    outside = tmp_path / "outside"
    ws.mkdir()
    ds.mkdir()
    outside.mkdir()

    secret = outside / "credentials.json"
    secret.write_text('{"api_key": "super-secret"}', encoding="utf-8")

    good = ds / "sample.txt"
    good.write_text("a sunny park", encoding="utf-8")

    sneaky_link = ds / "leak.txt"
    sneaky_link.symlink_to(secret)

    monkeypatch.setattr(dataset_media, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(dataset_media, "_WORKSPACE_ROOT", ws.resolve())
    monkeypatch.setattr(dataset_media, "_DATASETS_ROOT", ds.resolve())

    client = TestClient(app)

    # Legitimate file inside datasets/ works
    r_ok = client.get("/api/dataset/artifact", params={"path": str(good)})
    assert r_ok.status_code == 200
    assert r_ok.json()["caption"] == "a sunny park"

    # Absolute path outside allowed roots is rejected
    r_abs = client.get("/api/dataset/artifact", params={"path": str(secret)})
    assert r_abs.status_code == 404

    # Relative path traversal (../outside/credentials.json) is rejected
    r_rel = client.get("/api/dataset/artifact", params={"path": "datasets/../outside/credentials.json"})
    assert r_rel.status_code == 404

    # Symlink inside datasets/ pointing outside allowed roots is rejected
    r_sym = client.get("/api/dataset/artifact", params={"path": str(sneaky_link)})
    assert r_sym.status_code == 404
