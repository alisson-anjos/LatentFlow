"""Plato's Key v2 — Span-Flow Transformer Connector (pure PyTorch).

Combines three innovations for cross-tokenizer, cross-architecture hidden-state translation:
1. Purified Per-Channel Standardized Closed-Form Ridge (filters attention-sink outliers and
   standardizes all target channels equally so subtle phonetic/speech channels are never drowned out).
2. Span-Position-Aware Cross-Tokenizer Resampling: passes (rel_start, rel_end, span_ratio) inside
   each donor token alongside char-overlap resampling A @ H so split sub-tokens never stutter.
3. 2-Block Residual Span-Flow Transformer (Depthwise Conv1d k=3/5 + SwiGLU + Bidirectional
   Multi-Head Self-Attention + SwiGLU) zero-initialized on top of the Standardized Ridge anchor.
   Trains in minutes with zero donor backpropagation and runs in <2 ms at inference.
"""

from __future__ import annotations

import gc
import json
import math
import random
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from latentflow.training.platos_quantized_text_adapter import (
    SPEECH_QUOTE,
    reference_token_masks,
    speech_token_mask,
)


def pair_with_span_pos(
    x_donor: torch.Tensor,
    d_spans: list[tuple[int, int]],
    y_target: torch.Tensor,
    t_spans: list[tuple[int, int]],
    prompt: str,
    max_target_norm: float = 1000.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align donor states onto the target subword grid with relative span positions (rel_start, rel_end, span_ratio)."""
    tq, td = len(t_spans), len(d_spans)
    A = torch.zeros((tq, td), dtype=torch.float32)
    pos = torch.zeros((tq, 3), dtype=torch.float32)
    j0 = 0
    for i, (qs, qe) in enumerate(t_spans):
        if qe <= qs:
            pos[i, 1] = 1.0
            pos[i, 2] = 1.0
            continue
        while j0 < td and d_spans[j0][1] <= qs:
            j0 += 1
        best_j, best_ov = -1, 0
        ov_sum = 0.0
        for j in range(j0, td):
            ds, de = d_spans[j]
            if ds >= qe:
                break
            ov = min(qe, de) - max(qs, ds)
            if ov > 0:
                A[i, j] = ov
                ov_sum += ov
                if ov > best_ov:
                    best_ov = ov
                    best_j = j
        if ov_sum > 0:
            A[i] /= ov_sum
            ds, de = d_spans[best_j]
            d_len = max(1.0, float(de - ds))
            pos[i, 0] = max(0.0, min(1.0, (qs - ds) / d_len))
            pos[i, 1] = max(0.0, min(1.0, (qe - ds) / d_len))
            pos[i, 2] = max(0.0, min(1.0, (qe - qs) / d_len))
        else:
            pos[i, 1] = 1.0
            pos[i, 2] = 1.0

    covered = A.sum(dim=-1) > 0
    if max_target_norm and max_target_norm > 0.0:
        valid = covered & (y_target.float().norm(dim=-1) < float(max_target_norm))
        if not valid.any():
            valid = covered
    else:
        valid = covered

    cpu = torch.device("cpu")
    speech_m = speech_token_mask(prompt, t_spans, d_spans, device=cpu) & valid
    _, markers = reference_token_masks(prompt, t_spans, d_spans, device=cpu)
    ref_m = torch.stack(list(markers.values())).any(dim=0) & valid if markers else torch.zeros(tq, dtype=torch.bool)
    x_res = (A @ x_donor.float()).to(torch.bfloat16)
    return x_res, pos, y_target.to(torch.bfloat16), valid, speech_m, ref_m


class SpanFlowTransformer(nn.Module):
    """2-Block Residual Span-Flow Transformer (Conv1d k=3/5 + Bidirectional Self-Attention + SwiGLU)."""

    def __init__(self, d_in: int, d_out: int, hidden: int = 2048, n_heads: int = 16) -> None:
        super().__init__()
        if hidden % n_heads != 0:
            raise ValueError(f"SpanFlow hidden ({hidden}) must be divisible by n_heads ({n_heads}).")
        self.hidden = hidden
        self.n_heads = n_heads
        self.in_proj = nn.Linear(d_in + 3, hidden, bias=True)
        # Block 1: Multi-scale depthwise Conv1d (local phonetic neighborhood) + SwiGLU
        self.norm1 = nn.RMSNorm(hidden)
        self.conv3 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.conv5 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden)
        self.norm2 = nn.RMSNorm(hidden)
        self.ffn1_gu = nn.Linear(hidden, hidden * 2, bias=False)
        self.ffn1_down = nn.Linear(hidden, hidden, bias=False)
        # Block 2: Bidirectional Self-Attention (full sentence & reference context) + SwiGLU
        self.norm3 = nn.RMSNorm(hidden)
        self.qkv = nn.Linear(hidden, hidden * 3, bias=False)
        self.attn_out = nn.Linear(hidden, hidden, bias=False)
        self.norm4 = nn.RMSNorm(hidden)
        self.ffn2_gu = nn.Linear(hidden, hidden * 2, bias=False)
        self.out_proj = nn.Linear(hidden, d_out, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x_z: torch.Tensor, pos: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = x_z.shape
        h = self.in_proj(torch.cat([x_z, pos], dim=-1))
        h_n = self.norm1(h)
        if mask is not None:
            h_n = h_n * mask.unsqueeze(-1).to(h_n.dtype)
        ht = h_n.transpose(1, 2)
        h = h + 0.5 * (self.conv3(ht) + self.conv5(ht)).transpose(1, 2)
        g1, u1 = self.ffn1_gu(self.norm2(h)).chunk(2, dim=-1)
        h = h + self.ffn1_down(F.silu(g1) * u1)

        q, k, v = self.qkv(self.norm3(h)).chunk(3, dim=-1)
        hd = self.hidden // self.n_heads
        q = q.view(B, T, self.n_heads, hd).transpose(1, 2)
        k = k.view(B, T, self.n_heads, hd).transpose(1, 2)
        v = v.view(B, T, self.n_heads, hd).transpose(1, 2)
        attn_m = mask[:, None, None, :].bool() if mask is not None else None
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_m, is_causal=False)
        a = a.transpose(1, 2).contiguous().view(B, T, self.hidden)
        h = h + self.attn_out(a)
        g2, u2 = self.ffn2_gu(self.norm4(h)).chunk(2, dim=-1)
        return self.out_proj(F.silu(g2) * u2)


def solve_standardized_ridge(
    fit_data: list[tuple[torch.Tensor, ...]],
    device: torch.device,
    ridge_lambda: float = 1e4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve closed-form Ridge in per-channel standardized space on valid (non-sink) tokens."""
    all_x = torch.cat([d[0][d[3]].float() for d in fit_data], dim=0)
    all_y = torch.cat([d[2][d[3]].float() for d in fit_data], dim=0)
    in_mean = all_x.mean(dim=0)
    in_std = all_x.std(dim=0).clamp(min=1e-2)
    out_mean = all_y.mean(dim=0)
    out_std = all_y.std(dim=0).clamp(min=1e-2)

    d_in, d_out = all_x.shape[-1], all_y.shape[-1]
    in_m_g, in_s_g = in_mean.to(device), in_std.to(device)
    out_m_g, out_s_g = out_mean.to(device), out_std.to(device)
    xtx = torch.zeros((d_in, d_in), dtype=torch.float64, device=device)
    xty = torch.zeros((d_in, d_out), dtype=torch.float64, device=device)
    for start in range(0, len(all_x), 16384):
        xz = ((all_x[start:start + 16384].to(device) - in_m_g) / in_s_g).double()
        yz = ((all_y[start:start + 16384].to(device) - out_m_g) / out_s_g).double()
        xtx.addmm_(xz.T, xz)
        xty.addmm_(xz.T, yz)
    del all_x, all_y
    W_std = torch.linalg.solve(
        xtx + float(ridge_lambda) * torch.eye(d_in, dtype=torch.float64, device=device),
        xty,
    ).float()
    return W_std.cpu(), in_mean, in_std, out_mean, out_std


def train_spanflow_on_aligned_data(
    fit_data: list[tuple[torch.Tensor, ...]],
    val_data: list[tuple[torch.Tensor, ...]],
    output_path: Path,
    *,
    device: torch.device,
    metadata: dict[str, str],
    steps: int = 3000,
    batch_size: int = 32,
    hidden: int = 2048,
    n_heads: int = 16,
    lr: float = 5e-4,
    ridge_lambda: float = 1e4,
    speech_weight: float = 5.0,
    ref_weight: float = 3.0,
    vision_key_path: Optional[Path] = None,
    validate_every: int = 500,
    on_step: Callable[[int, float], None] = lambda s, l: None,
    on_validation: Callable[[int, dict[str, float]], None] = lambda s, m: None,
    should_stop: Callable[[], bool] = lambda: False,
) -> dict[str, str]:
    """Train Span-Flow v2.1 Transformer on aligned (x_res, pos, y, valid, speech_m, ref_m) tuples and export .safetensors."""
    rng = random.Random(42)
    W_std_init, in_mean, in_std, out_mean, out_std = solve_standardized_ridge(fit_data, device, ridge_lambda=ridge_lambda)
    d_in, d_out = W_std_init.shape
    in_m_g, in_s_g = in_mean.to(device), in_std.to(device)
    out_m_g, out_s_g = out_mean.to(device), out_std.to(device)

    connector = SpanFlowTransformer(d_in, d_out, hidden=hidden, n_heads=n_heads).to(device)
    W_param = nn.Parameter(W_std_init.to(device))
    b_param = nn.Parameter(torch.zeros(d_out, device=device))

    optimizer = torch.optim.AdamW([
        {"params": connector.parameters(), "lr": float(lr), "weight_decay": 0.015},
        {"params": [W_param, b_param], "lr": float(lr) * 0.2, "weight_decay": 0.005},
    ])
    warmup = max(1, min(120, steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, steps - warmup)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    val_X = [d[0].to(device) for d in val_data]
    val_P = [d[1].to(device) for d in val_data]
    val_Y = [d[2].to(device) for d in val_data]
    val_V = [d[3].to(device) for d in val_data]
    val_S = [d[4].to(device) for d in val_data]
    val_R = [d[5].to(device) for d in val_data]

    @torch.no_grad()
    def evaluate() -> dict[str, float]:
        ps, ys, sms, rms = [], [], [], []
        for x, pos, y, v, sm, rm in zip(val_X, val_P, val_Y, val_V, val_S, val_R):
            xz = (x.float() - in_m_g) / in_s_g
            base_z = xz @ W_param + b_param
            delta_z = connector(xz.unsqueeze(0), pos.unsqueeze(0)).squeeze(0)
            pred = (base_z + delta_z) * out_s_g + out_m_g
            ps.append(pred[v].float())
            ys.append(y[v].float())
            sms.append(sm[v])
            rms.append(rm[v])
        P = torch.cat(ps, dim=0)
        Y = torch.cat(ys, dim=0)
        SM = torch.cat(sms, dim=0)
        RM = torch.cat(rms, dim=0)
        r2 = 1.0 - (P - Y).square().sum().item() / max((Y - Y.mean(dim=0, keepdim=True)).square().sum().item(), 1e-6)
        mse = (P - Y).square().mean().item()
        cos = F.cosine_similarity(P, Y, dim=-1).mean().item()
        Pz = (P - out_m_g) / out_s_g
        Yz = (Y - out_m_g) / out_s_g
        std_r2 = 1.0 - (Pz - Yz).square().sum().item() / max((Yz - Yz.mean(dim=0, keepdim=True)).square().sum().item(), 1e-6)
        if SM.any():
            q_r2 = 1.0 - (P[SM] - Y[SM]).square().sum().item() / max((Y[SM] - Y[SM].mean(dim=0, keepdim=True)).square().sum().item(), 1e-6)
            q_std_r2 = 1.0 - (Pz[SM] - Yz[SM]).square().sum().item() / max((Yz[SM] - Yz[SM].mean(dim=0, keepdim=True)).square().sum().item(), 1e-6)
            q_mse = (P[SM] - Y[SM]).square().mean().item()
            q_cos = F.cosine_similarity(P[SM], Y[SM], dim=-1).mean().item()
        else:
            q_r2, q_std_r2, q_mse, q_cos = r2, std_r2, mse, cos
        ref_mse = (P[RM] - Y[RM]).square().mean().item() if RM.any() else 0.0
        return {
            "r2": round(r2, 5),
            "std_r2": round(std_r2, 5),
            "r2_quotes": round(q_r2, 5),
            "std_r2_quotes": round(q_std_r2, 5),
            "mse": round(mse, 4),
            "speech_mse": round(q_mse, 4),
            "cos": round(cos, 5),
            "speech_cos": round(q_cos, 5),
            "ref_mse": round(ref_mse, 4),
        }

    v0 = evaluate()
    on_validation(0, v0)
    best_score = (v0["r2_quotes"] + v0["std_r2_quotes"]) * 0.5
    best_state = (
        W_param.detach().cpu().clone(),
        b_param.detach().cpu().clone(),
        {k: t.detach().cpu().clone() for k, t in connector.state_dict().items()},
        v0,
        0,
    )

    use_amp = device.type == "cuda"
    for step in range(1, steps + 1):
        if should_stop():
            raise RuntimeError("Span-Flow training stopped by the user.")
        grp = [rng.randrange(len(fit_data)) for _ in range(min(batch_size, len(fit_data)))]
        max_l = max(fit_data[i][0].shape[0] for i in grp)
        B = len(grp)
        xb = torch.zeros((B, max_l, d_in), dtype=torch.float32, device=device)
        pb = torch.zeros((B, max_l, 3), dtype=torch.float32, device=device)
        yb = torch.zeros((B, max_l, d_out), dtype=torch.float32, device=device)
        vb = torch.zeros((B, max_l), dtype=torch.bool, device=device)
        sb = torch.zeros((B, max_l), dtype=torch.bool, device=device)
        rb = torch.zeros((B, max_l), dtype=torch.bool, device=device)
        mb = torch.zeros((B, max_l), dtype=torch.float32, device=device)
        for r, idx_i in enumerate(grp):
            x_i, p_i, y_i, v_i, s_i, r_i = fit_data[idx_i]
            L = x_i.shape[0]
            xb[r, :L] = x_i.to(device, non_blocking=True).float()
            pb[r, :L] = p_i.to(device, non_blocking=True).float()
            yb[r, :L] = y_i.to(device, non_blocking=True).float()
            vb[r, :L] = v_i.to(device, non_blocking=True)
            sb[r, :L] = s_i.to(device, non_blocking=True)
            rb[r, :L] = r_i.to(device, non_blocking=True)
            mb[r, :L] = 1.0

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            xz = (xb - in_m_g) / in_s_g
            yz = (yb - out_m_g) / out_s_g
            pred_z = (xz @ W_param + b_param) + connector(xz, pb, mask=mb)
            pred_raw = pred_z * out_s_g + out_m_g

            std_mse = (pred_z - yz).square().mean(dim=-1)
            raw_mse = (pred_raw - yb).square().mean(dim=-1)
            cos_loss = 1.0 - F.cosine_similarity(pred_raw.float(), yb.float(), dim=-1)

            with torch.no_grad():
                mean_e = std_mse[vb].mean()
                std_e = std_mse[vb].std().clamp(min=1e-3)
                hard_w = 1.0 + ((std_mse - mean_e) / std_e).clamp(min=0.0, max=2.0) * 0.5
            w = (vb.float() + sb.float() * max(0.0, speech_weight - 1.0) + rb.float() * max(0.0, ref_weight - 1.0)) * hard_w
            w_sum = w.sum().clamp(min=1.0)
            loss = (std_mse * w).sum() / w_sum + 0.25 * (raw_mse * w).sum() / w_sum + 1.5 * (cos_loss * w).sum() / w_sum

        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(connector.parameters()) + [W_param, b_param], 1.0)
        optimizer.step()
        scheduler.step()
        on_step(step, float(loss.detach()))

        if (validate_every and step % validate_every == 0) or step == steps:
            v = evaluate()
            on_validation(step, v)
            sc = (v["r2_quotes"] + v["std_r2_quotes"]) * 0.5
            if sc > best_score:
                best_score = sc
                best_state = (
                    W_param.detach().cpu().clone(),
                    b_param.detach().cpu().clone(),
                    {k: t.detach().cpu().clone() for k, t in connector.state_dict().items()},
                    v,
                    step,
                )

    best_W, best_b, best_conn, best_val, best_step = best_state
    R_folded = (best_W / in_std[:, None]) * out_std[None, :]
    t_mean_folded = out_mean + best_b * out_std
    tensors = {
        "R": R_folded.to(torch.float16).contiguous(),
        "scale": torch.tensor([1.0], dtype=torch.float16),
        "donor_mean": in_mean.to(torch.float16).contiguous(),
        "target_mean": t_mean_folded.to(torch.float16).contiguous(),
        "spanflow.W_std": best_W.to(torch.float16).contiguous(),
        "spanflow.b_std": best_b.to(torch.float16).contiguous(),
        "spanflow.in_mean": in_mean.to(torch.float16).contiguous(),
        "spanflow.in_std": in_std.to(torch.float16).contiguous(),
        "spanflow.out_mean": out_mean.to(torch.float16).contiguous(),
        "spanflow.out_std": out_std.to(torch.float16).contiguous(),
    }
    for k, t in best_conn.items():
        tensors[f"spanflow.{k}"] = t.to(torch.float16).contiguous()

    out_meta = dict(metadata)
    if vision_key_path and Path(vision_key_path).is_file():
        with safe_open(str(vision_key_path), framework="pt", device="cpu") as vf:
            vmeta = vf.metadata() or {}
            for k, v in vmeta.items():
                if k.startswith("vis_") or k in (
                    "has_vis_lora", "has_vision_projection", "vision_adapter_steps",
                    "vision_validation_cosine_adapter", "vision_validation_mse_adapter",
                    "vision_validation_mse_linear", "vision_validation_images",
                ):
                    out_meta[k] = v
            for k in vf.keys():
                if k.startswith("vis_lora.") or k.startswith("vision_"):
                    tensors[k] = vf.get_tensor(k)

    out_meta.update(
        format="platos_key_v1",
        alignment="char_overlap_qwen",
        variant="spanflow_v2",
        method="spanflow_v21_transformer",
        spanflow_arch="v21_transformer",
        spanflow_hidden=str(hidden),
        spanflow_heads=str(n_heads),
        spanflow_step=str(best_step),
        spanflow_val=json.dumps(best_val),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output_path), metadata=out_meta)
    gc.collect()
    return out_meta
