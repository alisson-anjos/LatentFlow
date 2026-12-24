"""Flow-matching timestep sampling, shared by the scheduler node and training backends."""

from __future__ import annotations

import ast
import math
from typing import Any, Sequence

import numpy as np

_FORMULA_ENV = {
    "exp": math.exp, "sin": math.sin, "cos": math.cos, "abs": abs, "sqrt": math.sqrt,
    "log": lambda v: math.log(max(v, 1e-8)), "min": min, "max": max, "pi": math.pi,
}


def _check_formula(expr: str) -> None:
    """Only arithmetic over ``t`` and the whitelisted functions."""
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant, ast.Load,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Compare, ast.IfExp,
               ast.Lt, ast.Gt, ast.LtE, ast.GtE)
    for node in ast.walk(ast.parse(expr, mode="eval")):
        if not isinstance(node, allowed) or (isinstance(node, ast.Name) and node.id not in {"t", *_FORMULA_ENV}):
            raise ValueError(f"Not allowed in the timestep formula: {ast.dump(node)[:60]}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and not (
            isinstance(node.right, ast.Constant) and abs(node.right.value) <= 16
        ):
            raise ValueError("Exponent must be a number up to 16.")


def _formula_samples(expr: str, grid: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    _check_formula(expr)
    weights = []
    for t in grid.tolist():
        w = float(eval(expr, {"__builtins__": {}, **_FORMULA_ENV}, {"t": t}))
        weights.append(w if math.isfinite(w) and w > 0 else 0.0)
    total = sum(weights)
    if total <= 0:
        raise ValueError("The timestep formula is zero everywhere.")
    return rng.choice(grid, size=count, p=np.asarray(weights) / total)


def sample_timesteps(
    params: dict[str, Any],
    count: int = 1,
    seed: int | None = None,
    progress: float = 0.0,
) -> np.ndarray:
    """Timesteps in (0, 1) following the Noise & Timestep Scheduler node settings."""
    rng = np.random.default_rng(seed)
    dist = str(params.get("distribution", "logit_normal") or "logit_normal")
    mu = float(params.get("logit_mean", 0.0) or 0.0)
    sigma = max(0.05, float(params.get("logit_std", 1.0) or 1.0))
    shift = max(0.1, float(params.get("flow_shift", 1.0) or 1.0))
    t_min = max(0.01, min(0.95, float(params.get("min_t", 0.05))))
    t_max = max(t_min + 0.02, min(0.99, float(params.get("max_t", 0.95))))
    p = max(0.0, min(1.0, float(progress)))

    def sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    if dist == "uniform":
        t = rng.uniform(t_min, t_max, count)
    elif dist == "low_noise_focus":
        t = sigmoid(rng.normal(1.1, 0.7, count))
    elif dist == "high_noise_focus":
        t = sigmoid(rng.normal(-1.1, 0.7, count))
    elif dist == "clean_end_likeness":
        mu_eff = 1.35 * p
        t = sigmoid(rng.normal(mu_eff, 0.75, count))
    elif dist == "beta":
        t = rng.beta(max(0.1, float(params.get("beta_alpha", 2.0))), max(0.1, float(params.get("beta_beta", 2.0))), count)
    elif dist == "custom_formula":
        expr = str(params.get("custom_pdf_formula", "1.0") or "1.0")
        return _formula_samples(expr, np.linspace(t_min, t_max, 256), count, rng)
    else:  # logit_normal, sigmoid_shifted
        t = sigmoid(rng.normal(mu, sigma, count))
    if abs(shift - 1.0) > 1e-4:
        # the usual flow shift (SD3, FLUX) acts on the noise level ``1 - t``: above 1 it trains noisier steps
        noise = 1.0 - t
        t = 1.0 - (shift * noise) / np.maximum(1e-6, 1.0 + (shift - 1.0) * noise)
    return np.clip(t, t_min, t_max)


def degraded_start(clean, start, noise, level: float):
    """Noisy input that starts from ``start`` (a degraded copy) and the velocity that leads from it to ``clean``.

    Sampling moves ``x - level * velocity`` to the clean estimate, so ``velocity = (x - clean) / level``. With
    ``start == clean`` this is the usual ``noise - clean``."""
    noisy = (1.0 - level) * start + level * noise
    return noisy, (noisy - clean) / level


def sample_sigma_grid(
    grid: Sequence[float],
    params: dict[str, Any],
    progress: float = 0.0,
    seed: int | None = None,
) -> float:
    """Sample a noise level from a distilled ``sigma_grid`` weighted by the Noise Scheduler settings."""
    sigmas = [float(s) for s in grid]
    if not sigmas:
        raise ValueError("sigma_grid must not be empty.")
    rng = np.random.default_rng(seed)
    if not params:
        return float(sigmas[int(rng.integers(0, len(sigmas)))])

    dist = str(params.get("distribution", "uniform") or "uniform")
    if dist == "uniform":
        return float(sigmas[int(rng.integers(0, len(sigmas)))])

    mu = float(params.get("logit_mean", 0.0) or 0.0)
    sigma = max(0.05, float(params.get("logit_std", 1.0) or 1.0))
    p = max(0.0, min(1.0, float(progress)))
    t_vals = np.clip(1.0 - np.asarray(sigmas, dtype=np.float64), 0.01, 0.99)
    logits = np.log(t_vals / (1.0 - t_vals))

    if dist == "low_noise_focus":
        weights = np.exp(-0.5 * ((logits - 1.1) / 0.7) ** 2) / (t_vals * (1.0 - t_vals))
    elif dist == "high_noise_focus":
        weights = np.exp(-0.5 * ((logits + 1.1) / 0.7) ** 2) / (t_vals * (1.0 - t_vals))
    elif dist == "clean_end_likeness":
        mu_eff = 1.35 * p
        weights = np.exp(-0.5 * ((logits - mu_eff) / 0.75) ** 2) / (t_vals * (1.0 - t_vals))
    elif dist == "beta":
        a = max(0.1, float(params.get("beta_alpha", 2.0)))
        b = max(0.1, float(params.get("beta_beta", 2.0)))
        weights = (t_vals ** (a - 1.0)) * ((1.0 - t_vals) ** (b - 1.0))
    elif dist == "custom_formula":
        expr = str(params.get("custom_pdf_formula", "1.0") or "1.0")
        _check_formula(expr)
        weights = np.asarray(
            [max(0.0, float(eval(expr, {"__builtins__": {}, **_FORMULA_ENV}, {"t": float(tv)}))) for tv in t_vals],
            dtype=np.float64,
        )
    else:  # logit_normal, sigmoid_shifted
        weights = np.exp(-0.5 * ((logits - mu) / sigma) ** 2) / (t_vals * (1.0 - t_vals))

    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        return float(sigmas[int(rng.integers(0, len(sigmas)))])
    probs = weights / total
    return float(rng.choice(sigmas, p=probs))
