from __future__ import annotations

import math
from typing import Any


_SAFE_MATH: dict[str, Any] = {
    "sin": math.sin,
    "cos": math.cos,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
    "min": min,
    "max": max,
    "pow": pow,
    "pi": math.pi,
    "e": math.e,
}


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
            val = float(eval(expr, {"__builtins__": {}}, env))
            if math.isfinite(val) and val >= 0.0:
                return val
        except Exception:
            pass

    # Default: cosine
    factor = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(base_lr * factor)
