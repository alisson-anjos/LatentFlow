from __future__ import annotations

import ast
import logging
import math
from typing import Any

logger = logging.getLogger("latentflow.lr_schedule")


def _safe_pow(base: float, exp: float) -> float:
    if not (math.isfinite(base) and math.isfinite(exp)) or abs(exp) > 16:
        raise ValueError("Exponent must be finite and have magnitude <= 16.")
    return math.pow(base, exp)


_SAFE_FUNCS: dict[str, Any] = {
    "sin": math.sin,
    "cos": math.cos,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
    "min": min,
    "max": max,
    "pow": _safe_pow,
}

_SAFE_MATH: dict[str, Any] = {
    **_SAFE_FUNCS,
    "pi": math.pi,
    "e": math.e,
}

_LR_VARS = frozenset({"lr", "p", "progress", "step", "max_steps", "min_ratio"})
_ALLOWED_NAMES = _LR_VARS | frozenset(_SAFE_MATH)
_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant, ast.Load,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.USub, ast.UAdd, ast.Not, ast.BoolOp, ast.And, ast.Or,
    ast.Compare, ast.IfExp, ast.Lt, ast.Gt, ast.LtE, ast.GtE, ast.Eq, ast.NotEq,
)


def _const_number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _const_number(node.operand)
        if inner is not None:
            return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _check_lr_formula(expr: str) -> None:
    """Validate a custom LR formula AST against a strict arithmetic allowlist."""
    if len(expr) > 512:
        raise ValueError("Custom LR formula is too long (max 512 chars).")
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f"Disallowed syntax in LR formula: {type(node).__name__}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, bool)):
            raise ValueError(f"Disallowed constant type in LR formula: {type(node.value).__name__}")
        if isinstance(node, ast.Name) and node.id not in _ALLOWED_NAMES:
            raise ValueError(f"Unknown identifier in LR formula: {node.id!r}")
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS):
                raise ValueError("Only whitelisted math functions may be called in LR formula.")
            if node.keywords:
                raise ValueError("Keyword arguments are not allowed in LR formula.")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exp_val = _const_number(node.right)
            if exp_val is None or abs(exp_val) > 16:
                raise ValueError("Exponent in LR formula must be a constant number with |exp| <= 16.")


def compute_scheduled_lr(
    base_lr: float,
    step: int,
    max_steps: int,
    sched_params: dict[str, Any] | None = None,
) -> float:
    """Compute learning rate for the current step given LR Scheduler node params."""
    cfg = sched_params or {}
    curve = str(cfg.get("schedule_type", "cosine")).strip().lower()
    min_ratio = max(0.0, min(1.0, float(cfg.get("min_lr_ratio", 0.1))))
    num_cycles = max(1, int(cfg.get("num_cycles", 2)))
    raw_warmup = cfg.get("warmup_steps", None)
    if raw_warmup is None:
        warmup_steps = min(100, max(1, max_steps // 10))
    else:
        warmup_steps = max(0, int(raw_warmup))

    if curve == "constant":
        return float(base_lr)

    if warmup_steps > 0 and step <= warmup_steps and curve != "custom_formula":
        return float(base_lr * (step / max(1, warmup_steps)))

    prog = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    prog = max(0.0, min(1.0, prog))

    if curve == "constant_with_warmup":
        return float(base_lr)

    if curve == "linear":
        factor = min_ratio + (1.0 - min_ratio) * (1.0 - prog)
        return float(base_lr * factor)

    if curve == "cosine_with_restarts":
        cycle_prog = (prog * num_cycles) % 1.0
        if prog >= 1.0:
            cycle_prog = 1.0
        factor = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * cycle_prog))
        return float(base_lr * factor)

    if curve == "wsd":
        # Warmup-Stable-Decay: stay flat until 80%, then cosine-decay over final 20%
        if prog < 0.8:
            return float(base_lr)
        decay_p = (prog - 0.8) / 0.2
        factor = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * decay_p))
        return float(base_lr * factor)

    if curve == "rex":
        # Reflected Exponential (REX) schedule
        rem = 1.0 - prog
        rex_val = rem / (0.5 + 0.5 * rem)
        factor = min_ratio + (1.0 - min_ratio) * rex_val
        return float(base_lr * factor)

    if curve == "custom_formula":
        expr = str(cfg.get("custom_lr_formula", "lr * (0.1 + 0.9 * (1 - p)**2)")).strip()
        p_total = max(0.0, min(1.0, step / max(1, max_steps)))
        env = dict(_SAFE_MATH)
        env.update(
            {
                "lr": float(base_lr),
                "p": p_total,
                "progress": p_total,
                "step": float(step),
                "max_steps": float(max(1, max_steps)),
                "min_ratio": min_ratio,
            }
        )
        try:
            _check_lr_formula(expr)
            val = float(eval(compile(ast.parse(expr, mode="eval"), "<lr_formula>", "eval"), {"__builtins__": {}}, env))
            if math.isfinite(val) and val >= 0.0:
                return val
        except Exception as exc:
            logger.warning("Rejected custom_lr_formula %r (%s); falling back to cosine.", expr[:80], exc)

    # Default: cosine
    factor = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(base_lr * factor)
