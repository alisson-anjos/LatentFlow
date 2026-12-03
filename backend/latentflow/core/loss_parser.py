from __future__ import annotations

import ast
import math
from typing import Any, Callable


class LossExpressionError(ValueError):
    """Raised when a custom loss formula contains invalid or unsafe syntax."""


ALLOWED_FUNCS = {
    "mse",
    "l1",
    "huber",
    "smooth_l1",
    "cosine",
    "charbonnier",
    "mean",
    "abs",
    "sqrt",
    "log",
    "exp",
    "clamp",
}

ALLOWED_VARS = {
    "pred",
    "target",
    "noise",
    "latent",
    "guide",
    "weight",
    "step",
}


def _validate_ast(node: ast.AST) -> None:
    if isinstance(node, ast.Expression):
        _validate_ast(node.body)
    elif isinstance(node, ast.BinOp):
        if not isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            raise LossExpressionError(f"Unsupported operator: {type(node.op).__name__}")
        if isinstance(node.op, ast.Pow):
            # Python integer powers such as 9**9**9 would hang the server
            exp = node.right.operand if isinstance(node.right, ast.UnaryOp) else node.right
            if not (isinstance(exp, ast.Constant) and isinstance(exp.value, (int, float)) and abs(exp.value) <= 16):
                raise LossExpressionError("Exponent must be a number between -16 and 16.")
            if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Pow):
                raise LossExpressionError("Chained powers are not allowed.")
        _validate_ast(node.left)
        _validate_ast(node.right)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise LossExpressionError(f"Unsupported unary op: {type(node.op).__name__}")
        _validate_ast(node.operand)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise LossExpressionError("Only direct function calls are allowed.")
        if node.func.id not in ALLOWED_FUNCS:
            raise LossExpressionError(
                f"Function '{node.func.id}' is not allowed. Allowed: {sorted(ALLOWED_FUNCS)}"
            )
        for arg in node.args:
            _validate_ast(arg)
        for kw in node.keywords:
            _validate_ast(kw.value)
    elif isinstance(node, ast.Name):
        if node.id not in ALLOWED_VARS:
            raise LossExpressionError(
                f"Variable '{node.id}' is not allowed. Allowed: {sorted(ALLOWED_VARS)}"
            )
    elif isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise LossExpressionError("Only numeric constants are allowed.")
    else:
        raise LossExpressionError(f"Disallowed expression element: {type(node).__name__}")


def _build_math_env(backend: str = "auto") -> dict[str, Any]:
    """Builds tensor-compatible loss ops using PyTorch if available, else NumPy."""
    if backend in ("auto", "torch"):
        try:
            import torch
            import torch.nn.functional as F

            return {
                "mse": lambda a, b: F.mse_loss(a, b.to(a.dtype) if isinstance(b, torch.Tensor) else b),
                "l1": lambda a, b: F.l1_loss(a, b.to(a.dtype) if isinstance(b, torch.Tensor) else b),
                "huber": lambda a, b, delta=1.0: F.huber_loss(a, b.to(a.dtype) if isinstance(b, torch.Tensor) else b, delta=delta),
                "smooth_l1": lambda a, b: F.smooth_l1_loss(a, b.to(a.dtype) if isinstance(b, torch.Tensor) else b),
                "cosine": lambda a, b: 1.0 - F.cosine_similarity(a.flatten(1), b.to(a.dtype).flatten(1)).mean(),
                "charbonnier": lambda a, b, eps=1e-3: torch.sqrt((a - (b.to(a.dtype) if isinstance(b, torch.Tensor) else b)) ** 2 + eps**2).mean(),
                "mean": lambda x: x.mean() if hasattr(x, "mean") else x,
                "abs": lambda x: torch.abs(x) if hasattr(x, "abs") else abs(x),
                "sqrt": lambda x: torch.sqrt(x) if hasattr(x, "sqrt") else math.sqrt(x),
                "log": lambda x: torch.log(x + 1e-8) if hasattr(x, "log") else math.log(x + 1e-8),
                "exp": lambda x: torch.exp(x) if hasattr(x, "exp") else math.exp(x),
                "clamp": lambda x, lo=0.0, hi=1.0: torch.clamp(x, lo, hi) if hasattr(x, "clamp") else max(lo, min(hi, x)),
            }
        except ImportError:
            if backend == "torch":
                raise

    import numpy as np

    return {
        "mse": lambda a, b: float(np.mean((a - b) ** 2)),
        "l1": lambda a, b: float(np.mean(np.abs(a - b))),
        "huber": lambda a, b, delta=1.0: float(
            np.mean(
                np.where(
                    np.abs(a - b) <= delta,
                    0.5 * (a - b) ** 2,
                    delta * (np.abs(a - b) - 0.5 * delta),
                )
            )
        ),
        "smooth_l1": lambda a, b: float(np.mean(np.abs(a - b))),
        "cosine": lambda a, b: float(
            1.0 - np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
        ),
        "charbonnier": lambda a, b, eps=1e-3: float(np.mean(np.sqrt((a - b) ** 2 + eps**2))),
        "mean": lambda x: float(np.mean(x)),
        "abs": lambda x: np.abs(x),
        "sqrt": lambda x: np.sqrt(x),
        "log": lambda x: np.log(x + 1e-8),
        "exp": lambda x: np.exp(x),
        "clamp": lambda x, lo=0.0, hi=1.0: np.clip(x, lo, hi),
    }


def compile_loss_expression(
    formula: str, backend: str = "auto"
) -> Callable[..., Any]:
    """Safely compiles a user-authored loss formula into a callable."""
    cleaned = (formula or "").strip()
    if not cleaned:
        raise LossExpressionError("Loss formula cannot be empty.")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise LossExpressionError(f"Syntax error in loss formula: {exc.msg}") from exc

    _validate_ast(tree)
    code = compile(tree, "<custom_loss>", "eval")
    funcs = _build_math_env(backend=backend)

    def evaluate(**variables: Any) -> Any:
        env = dict(funcs)
        env.update(variables)
        return eval(code, {"__builtins__": {}}, env)  # noqa: S307

    return evaluate
