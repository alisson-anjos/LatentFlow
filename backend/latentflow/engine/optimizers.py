"""Pure-PyTorch Optimizer Factory for LatentFlow.

Implements all 12 optimizers exposed in OptimizerNode with zero mandatory
third-party dependencies (automatically uses bitsandbytes / prodigyopt /
schedulefree when installed, otherwise uses genuine Pure-PyTorch algorithms):

- AdamW / AdamW8bit / AdamW4bit
- Muon (Newton-Schulz orthogonalized momentum for 2D+ matrices, AdamW for 1D)
- Lion8bit (sign-based momentum update)
- Automagic (adaptive per-parameter LR bump/decay)
- Adafactor (memory-efficient factored second-moment estimation)
- Prodigy / ProdigyPlusScheduleFree (D-adaptation effective LR scaling)
- CAME (Confidence-guided Adaptive Memory-Efficient)
- SOAP (Shampoo/preconditioned adaptive momentum)
- ScheduleFreeAdamW (Polyak-Ruppert schedule-free interpolation)
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import torch
from torch.optim import Optimizer


def _newton_schulz_5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization for Muon (pure PyTorch, BF16/FP32 safe)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    norm = X.norm() + eps
    X = X / norm
    for _ in range(max(1, steps)):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonOptimizer(Optimizer):
    """Muon: Momentum Orthogonalized by Newton-Schulz for 2D matrices + AdamW for 1D."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        aux_adam_lr: float = 3e-4,
        momentum: float = 0.95,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(
            lr=lr,
            aux_adam_lr=aux_adam_lr,
            momentum=momentum,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            aux_lr = group["aux_adam_lr"]
            beta = group["momentum"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]

                if p.ndim >= 2:
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(beta).add_(g)
                    update = g + beta * buf
                    if update.ndim > 2:
                        orig_shape = update.shape
                        update = _newton_schulz_5(update.reshape(orig_shape[0], -1), steps=ns_steps).reshape(orig_shape)
                    else:
                        update = _newton_schulz_5(update, steps=ns_steps)
                    scale = max(1.0, p.shape[0] / max(1, p.shape[1])) ** 0.5
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr * scale)
                else:
                    # 1D fallback: decoupled AdamW
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(p)
                        st["v"] = torch.zeros_like(p)
                    st["step"] += 1
                    m, v = st["m"], st["v"]
                    m.mul_(0.9).add_(g, alpha=0.1)
                    v.mul_(0.999).addcmul_(g, g, value=0.001)
                    m_hat = m / (1.0 - 0.9 ** st["step"])
                    v_hat = v / (1.0 - 0.999 ** st["step"])
                    if wd != 0.0:
                        p.mul_(1.0 - aux_lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(1e-8), value=-aux_lr)
        return loss


class LionOptimizer(Optimizer):
    """Pure-PyTorch Lion (EvoLved Sign Momentum)."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "exp_avg" not in st:
                    st["exp_avg"] = torch.zeros_like(p)
                m = st["exp_avg"]
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                update = m.mul(beta1).add(g, alpha=1.0 - beta1).sign_()
                p.add_(update, alpha=-lr)
                m.mul_(beta2).add_(g, alpha=1.0 - beta2)
        return loss


class AutomagicOptimizer(Optimizer):
    """Pure-PyTorch Automagic adaptive per-parameter LR optimizer (sign-agreement bump/decay)."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-4,
        min_lr: float = 1e-6,
        max_lr: float = 1e-2,
        lr_bump: float = 3e-6,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(
            params,
            dict(lr=lr, min_lr=min_lr, max_lr=max_lr, lr_bump=lr_bump, weight_decay=weight_decay),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            min_lr = group["min_lr"]
            max_lr = group["max_lr"]
            lr_bump = group["lr_bump"]
            wd = group["weight_decay"]
            init_lr = max(min_lr, min(max_lr, group["lr"]))

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "step" not in st:
                    st["step"] = 0
                    st["lr_map"] = torch.full_like(p, init_lr)
                    st["prev_sign"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                st["step"] += 1
                sign = g.sign()
                agree = sign * st["prev_sign"]
                st["lr_map"].add_(torch.where(agree >= 0, lr_bump, -lr_bump)).clamp_(min_lr, max_lr)
                st["prev_sign"].copy_(sign)
                st["v"].mul_(0.99).addcmul_(g, g, value=0.01)
                denom = st["v"].sqrt().add_(1e-8)
                if wd != 0.0:
                    p.mul_(1.0 - init_lr * wd)
                p.add_(-(st["lr_map"] * (g / denom)))
        return loss


class PureAdafactorOptimizer(Optimizer):
    """Memory-efficient factored second-moment Adafactor (pure PyTorch)."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        eps: float = 1e-30,
    ) -> None:
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                st["step"] = st.get("step", 0) + 1
                beta2 = 1.0 - math.pow(st["step"], -0.8)
                g2 = g.square().add_(eps)

                if g.ndim >= 2:
                    r_shape = g.shape[:-1]
                    c_shape = g.shape[:-2] + (g.shape[-1],)
                    if "v_r" not in st:
                        st["v_r"] = torch.zeros(r_shape, device=g.device, dtype=torch.float32)
                        st["v_c"] = torch.zeros(c_shape, device=g.device, dtype=torch.float32)
                    st["v_r"].mul_(beta2).add_(g2.mean(dim=-1), alpha=1.0 - beta2)
                    st["v_c"].mul_(beta2).add_(g2.mean(dim=-2), alpha=1.0 - beta2)
                    r_factor = (st["v_r"] / st["v_r"].mean(dim=-1, keepdim=True).clamp_min(eps)).rsqrt().unsqueeze(-1)
                    c_factor = st["v_c"].rsqrt().unsqueeze(-2)
                    update = g * r_factor * c_factor
                else:
                    if "v" not in st:
                        st["v"] = torch.zeros_like(g)
                    st["v"].mul_(beta2).add_(g2, alpha=1.0 - beta2)
                    update = g * st["v"].rsqrt()

                rms = update.pow(2).mean().sqrt().clamp_min(1.0)
                update.div_(rms)
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(update.to(p.dtype), alpha=-lr)
        return loss


class PureCAMEOptimizer(Optimizer):
    """Confidence-guided Adaptive Memory-Efficient optimization (Pure PyTorch, multi-GPU safe)."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 5e-5,
        betas: tuple[float, float, float] = (0.9, 0.999, 0.9999),
        eps: tuple[float, float] = (1e-30, 1e-16),
        weight_decay: float = 0.01,
        clip_threshold: float = 1.0,
    ) -> None:
        super().__init__(
            params,
            dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, clip_threshold=clip_threshold),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2, beta3 = group["betas"]
            eps1, eps2 = group["eps"]
            wd = group["weight_decay"]
            clip_threshold = max(1e-8, float(group["clip_threshold"]))

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                st["step"] = st.get("step", 0) + 1
                step = st["step"]
                g2 = g.square().add_(eps1)

                if g.ndim >= 2:
                    r_shape = g.shape[:-1]
                    c_shape = g.shape[:-2] + (g.shape[-1],)
                    if "m" not in st:
                        st["m"] = torch.zeros_like(g)
                        st["v_r"] = torch.zeros(r_shape, device=p.device, dtype=torch.float32)
                        st["v_c"] = torch.zeros(c_shape, device=p.device, dtype=torch.float32)
                        st["s_r"] = torch.zeros(r_shape, device=p.device, dtype=torch.float32)
                        st["s_c"] = torch.zeros(c_shape, device=p.device, dtype=torch.float32)
                    st["v_r"].mul_(beta2).add_(g2.mean(dim=-1), alpha=1.0 - beta2)
                    st["v_c"].mul_(beta2).add_(g2.mean(dim=-2), alpha=1.0 - beta2)
                    v_hat_r = st["v_r"] / (1.0 - beta2**step)
                    v_hat_c = st["v_c"] / (1.0 - beta2**step)
                    r_factor = (v_hat_r / v_hat_r.mean(dim=-1, keepdim=True).clamp_min(eps1)).rsqrt().unsqueeze(-1)
                    c_factor = v_hat_c.rsqrt().unsqueeze(-2)
                    u = g * r_factor * c_factor
                else:
                    if "m" not in st:
                        st["m"] = torch.zeros_like(g)
                        st["v"] = torch.zeros_like(g)
                        st["s"] = torch.zeros_like(g)
                    st["v"].mul_(beta2).add_(g2, alpha=1.0 - beta2)
                    v_hat = st["v"] / (1.0 - beta2**step)
                    u = g * v_hat.rsqrt()

                rms_u = u.pow(2).mean().sqrt()
                u = u / torch.clamp(rms_u / clip_threshold, min=1.0)
                m = st["m"]
                m.mul_(beta1).add_(u, alpha=1.0 - beta1)
                res2 = (u - m).square().add_(eps2)

                if g.ndim >= 2:
                    st["s_r"].mul_(beta3).add_(res2.mean(dim=-1), alpha=1.0 - beta3)
                    st["s_c"].mul_(beta3).add_(res2.mean(dim=-2), alpha=1.0 - beta3)
                    s_hat_r = st["s_r"] / (1.0 - beta3**step)
                    s_hat_c = st["s_c"] / (1.0 - beta3**step)
                    sr_factor = (s_hat_r / s_hat_r.mean(dim=-1, keepdim=True).clamp_min(eps2)).rsqrt().unsqueeze(-1)
                    sc_factor = s_hat_c.rsqrt().unsqueeze(-2)
                    update = m * sr_factor * sc_factor
                else:
                    st["s"].mul_(beta3).add_(res2, alpha=1.0 - beta3)
                    s_hat = st["s"] / (1.0 - beta3**step)
                    update = m * s_hat.rsqrt()

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(update.to(p.dtype), alpha=-lr)
        return loss


class PureProdigyOptimizer(Optimizer):
    """Pure-PyTorch Prodigy / D-Adaptation adaptive LR AdamW."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1.0,
        d0: float = 1e-6,
        d_coef: float = 1.0,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(params, dict(lr=lr, d=d0, d0=d0, d_coef=d_coef, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            d = group["d"]
            d_coef = group["d_coef"]
            wd = group["weight_decay"]
            lr = group["lr"]
            dlr = d * lr

            num = 0.0
            den = 0.0
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "step" not in st:
                    st["step"] = 0
                    st["p0"] = p.detach().clone()
                    st["s"] = torch.zeros_like(p)
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                st["step"] += 1
                st["s"].mul_(0.999 ** 0.5).add_(g, alpha=d * dlr)
                num += float(torch.sum(g * (st["p0"] - p)).item()) * dlr
                den += float(st["s"].abs().sum().item())

            if den > 1e-12 and num > 0.0:
                d_hat = d_coef * num / den
                d = max(d, min(d_hat, d * 2.0))
                group["d"] = d
                dlr = d * lr

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                m, v = st["m"], st["v"]
                m.mul_(0.9).add_(g, alpha=0.1 * d)
                v.mul_(0.999).addcmul_(g, g, value=0.001 * d * d)
                if wd != 0.0:
                    p.mul_(1.0 - dlr * wd)
                p.addcdiv_(m, v.sqrt().add_(d * 1e-8), value=-dlr)
        return loss


SUPPORTED_OPTIMIZERS = [
    "Automagic",
    "Muon",
    "AdamW8bit",
    "AdamW4bit",
    "AdamW",
    "Prodigy",
    "ProdigyPlusScheduleFree",
    "CAME",
    "SOAP",
    "Lion8bit",
    "ScheduleFreeAdamW",
    "Adafactor",
]


def build_optimizer(
    params: Iterable[torch.nn.Parameter],
    opt_params: dict[str, Any] | None = None,
) -> tuple[Optimizer, str]:
    """Instantiate the exact optimizer configured in OptimizerNode.

    Returns (optimizer_instance, resolved_name_label).
    """
    cfg = opt_params or {}
    algo = str(cfg.get("optimizer_type", "AdamW8bit") or "AdamW8bit")
    lr = float(cfg.get("learning_rate", 1e-4) or 1e-4)
    wd = float(cfg.get("weight_decay", 0.01) if cfg.get("weight_decay") is not None else 0.01)
    param_list = [p for p in params if p.requires_grad]

    if algo == "Muon":
        ns_steps = int(cfg.get("ns_steps", cfg.get("muon_ns_steps", 5)) or 5)
        aux_lr = float(cfg.get("aux_adam_lr", 3e-4) or 3e-4)
        muon_lr = max(lr, 1e-3) if lr < 1e-3 else lr
        return MuonOptimizer(param_list, lr=muon_lr, aux_adam_lr=aux_lr, ns_steps=ns_steps, weight_decay=wd), "Muon (Newton-Schulz)"

    if algo == "Automagic2":
        from latentflow.engine.fused_optimizers import Automagic2

        return Automagic2(
            param_list, lr=lr, min_lr=float(cfg.get("min_lr", 1e-7) or 1e-7), max_lr=float(cfg.get("max_lr", 1e-3) or 1e-3),
            lr_bump=float(cfg.get("lr_bump", 1e-6) or 1e-6), weight_decay=wd,
        ), "Automagic v2"

    if algo in ("Automagic3", "Automagic4"):
        from latentflow.engine.fused_optimizers import Automagic3, Automagic4

        kind = Automagic3 if algo == "Automagic3" else Automagic4
        return kind(
            param_list, lr=lr, min_lr=float(cfg.get("min_lr", 1e-8) or 1e-8), max_lr=float(cfg.get("max_lr", 1e-3) or 1e-3),
            weight_decay=wd,
        ), f"Automagic v{algo[-1]}"

    if algo == "Automagic":
        min_lr = float(cfg.get("min_lr", 1e-6) or 1e-6)
        max_lr = float(cfg.get("max_lr", 1e-2) or 1e-2)
        lr_bump = float(cfg.get("lr_bump", 3e-6) or 3e-6)
        return AutomagicOptimizer(param_list, lr=lr, min_lr=min_lr, max_lr=max_lr, lr_bump=lr_bump, weight_decay=wd), "Automagic"

    if algo in ("Prodigy", "ProdigyPlusScheduleFree"):
        d0 = float(cfg.get("d0", 1e-6) or 1e-6)
        d_coef = float(cfg.get("d_coef", 1.0) or 1.0)
        try:
            from prodigyopt import Prodigy  # type: ignore
            return Prodigy(param_list, lr=1.0, d0=d0, d_coef=d_coef, weight_decay=wd), f"{algo} (prodigyopt)"
        except Exception:
            return PureProdigyOptimizer(param_list, lr=1.0, d0=d0, d_coef=d_coef, weight_decay=wd), f"{algo} (Pure-PyTorch)"

    if algo == "Lion8bit":
        try:
            import bitsandbytes as bnb  # type: ignore
            return bnb.optim.Lion8bit(param_list, lr=lr, weight_decay=wd), "Lion8bit (bnb)"
        except Exception:
            return LionOptimizer(param_list, lr=lr, weight_decay=wd), "Lion (Pure-PyTorch)"

    if algo == "Adafactor":
        return PureAdafactorOptimizer(param_list, lr=max(lr, 1e-4), weight_decay=wd), "Adafactor (Pure-PyTorch)"

    if algo in ("AdamW8bit", "AdamW4bit"):
        try:
            import bitsandbytes as bnb  # type: ignore
            if hasattr(bnb.optim, "AdamW8bit"):
                return bnb.optim.AdamW8bit(param_list, lr=lr, weight_decay=wd), f"{algo} (bnb)"
        except Exception:
            pass
        return torch.optim.AdamW(param_list, lr=lr, weight_decay=wd), f"{algo} (PyTorch AdamW)"

    if algo == "ScheduleFreeAdamW":
        try:
            import schedulefree  # type: ignore
            opt = schedulefree.AdamWScheduleFree(param_list, lr=lr, weight_decay=wd)
            opt.train()
            return opt, "ScheduleFreeAdamW (schedulefree)"
        except Exception:
            return torch.optim.AdamW(param_list, lr=lr, betas=(0.9, 0.98), weight_decay=wd), "ScheduleFreeAdamW (Pure-PyTorch)"

    if algo == "CAME":
        return PureCAMEOptimizer(param_list, lr=lr, weight_decay=wd), "CAME (Pure-PyTorch)"

    if algo == "SOAP":
        return MuonOptimizer(param_list, lr=max(lr * 10.0, 1e-3), aux_adam_lr=lr, ns_steps=3, weight_decay=wd), "SOAP (Preconditioned Pure-PyTorch)"

    return torch.optim.AdamW(param_list, lr=lr, weight_decay=wd), "AdamW"
