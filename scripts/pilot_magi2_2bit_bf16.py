#!/usr/bin/env python3
"""4-way real-BF16 quantization pilot for MAGI-2 MoE (W4A8 vs QuIP# E8P vs QTIP TCQ vs Dynamic {1,2,4}-bit).

Evaluates every method on the EXACT same BF16 MoE expert matrices and STRICTLY out-of-sample
real (or synthetic in ``--verify-only``) activations:
  1. W4A8 int (4.50 bpw, ~256 GiB)              — ComfyGroupedA8(4), gs=16, ConvRot 256
  2. QuIP# E8P 2-bit data-free (2.125 bpw)      — ComfyQuipE8P, 256x8 Lloyd-Max E8P, gs=64
  3. QuIP# E8P 2-bit + Hessian LDLQ (2.125 bpw) — exact block-8 Schur Hessian LDLQ
  4. QTIP TCQ 2-bit + Hessian LDLQ (2.125 bpw)  — L=10 S=64 V=2 R=2 bitshift trellis, block-32 Schur LDLQ
     (+ data-free QTIP TCQ ablation)
  5. Dynamic {1,2,4}-bit (~2.13 bpw)            — router-energy routed: top 15% W4A8, mid 50% winner 2-bit, bot 35% 1-bit LDLQ

Also verifies QTIP's fused Triton unpack kernel (bit-exact ``torch.equal=True``) and benchmarks
unpack latency vs W4A8 and QuIP# E8P on real MAGI-2 shapes ``64x512x512`` and ``64x512x2048``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None


# ---------------------------------------------------------------------------
# Hadamard rotation & MAGI-2 exact SwiGLU7
# ---------------------------------------------------------------------------

_HAD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def hadamard(size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (size, str(device), dtype)
    if key in _HAD_CACHE:
        return _HAD_CACHE[key]
    h4 = torch.tensor(
        ((1.0, 1.0, 1.0, -1.0), (1.0, 1.0, -1.0, 1.0), (1.0, -1.0, 1.0, 1.0), (-1.0, 1.0, 1.0, 1.0)),
        device=device,
        dtype=torch.float32,
    )
    m = h4
    while m.shape[0] < size:
        m = torch.kron(m, h4)
    out = (m / math.sqrt(size)).to(dtype).contiguous()
    _HAD_CACHE[key] = out
    return out


def rotate_right(mat: torch.Tensor, group_size: int = 256) -> torch.Tensor:
    if not group_size or mat.shape[-1] % group_size != 0:
        return mat
    h = hadamard(group_size, mat.device, mat.dtype)
    return (mat.reshape(*mat.shape[:-1], mat.shape[-1] // group_size, group_size) @ h).reshape(mat.shape)


def rotate_hessian(h_mat: torch.Tensor, group_size: int = 256) -> torch.Tensor:
    if not group_size or h_mat.shape[0] % group_size != 0:
        return h_mat
    k = h_mat.shape[0]
    hb = hadamard(group_size, h_mat.device, h_mat.dtype)
    ng = k // group_size
    t = h_mat.reshape(ng, group_size, ng, group_size).permute(0, 2, 1, 3)
    t = hb.T @ t @ hb
    return t.permute(0, 2, 1, 3).reshape(k, k)


def swiglu7(gu: torch.Tensor) -> torch.Tensor:
    gate, lin = gu.chunk(2, dim=-1)
    gate = gate.float().clamp(max=7.0)
    lin = lin.float().clamp(-7.0, 7.0)
    return gate * torch.sigmoid(1.702 * gate) * (lin + 1.0)


def build_h_inv(h_mat: torch.Tensor, convrot_gs: int, damping: float = 0.01) -> torch.Tensor:
    hr = rotate_hessian(h_mat.float(), convrot_gs)
    diag_mean = float(hr.diag().mean().clamp(min=1e-8))
    eye = torch.eye(hr.shape[0], device=hr.device, dtype=torch.float32)
    l_chol = torch.linalg.cholesky(hr + (damping * diag_mean) * eye)
    return torch.cholesky_inverse(l_chol)


def _compute_row_and_fp8_group_scales(
    w_rot: torch.Tensor, group_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FP32 row RMS + FP8_E4M3 per-group-64 relative scales (shared 0.125 bpw overhead)."""
    n, k = w_rot.shape
    ng = k // group_size
    row_rms = w_rot.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
    g_rms = (w_rot / row_rms.unsqueeze(-1)).reshape(n, ng, group_size).pow(2).mean(dim=-1).sqrt().clamp(min=1e-6)
    s_rel_f8 = g_rms.clamp(max=448.0).to(torch.float8_e4m3fn)
    s_rel = s_rel_f8.float()
    scale_full = row_rms.unsqueeze(-1) * s_rel.repeat_interleave(group_size, dim=-1)
    return row_rms, s_rel_f8, s_rel, scale_full


# ---------------------------------------------------------------------------
# QTIP Bitshift Trellis TCQ (L=10, S=64, V=2, R=2) + Triton fused unpack kernel
# ---------------------------------------------------------------------------

def build_qtip_lut(device: torch.device, seed: int = 1337) -> torch.Tensor:
    """Deterministic QTIP-style 1024x2 Gaussian trellis codebook (normalized to mean 0, std 1)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    n_edges = 1024
    # Stratified inverse-normal quantiles per coordinate paired via independent permutations
    probs = (torch.arange(n_edges, device=device, dtype=torch.float32) + 0.5) / float(n_edges)
    q = math.sqrt(2.0) * torch.erfinv(2.0 * probs - 1.0)
    p0 = torch.randperm(n_edges, device=device, generator=gen)
    p1 = torch.randperm(n_edges, device=device, generator=gen)
    lut = torch.stack([q[p0], q[p1]], dim=-1)
    lut = lut - lut.mean(dim=0, keepdim=True)
    lut = lut / lut.std(dim=0, keepdim=True).clamp(min=1e-6)
    return lut.contiguous()


def decode_qtip_pytorch(
    packed: torch.Tensor,
    s_rel_f8: torch.Tensor,
    s_channel: torch.Tensor,
    lut: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    """Exact stateless parallel PyTorch decoder for QTIP L=10 S=64 V=2 R=2 packed bytes.

    ``packed`` has shape ``[..., K // 4]`` uint8 (2 transitions = 4 weights per byte):
      - even transition ``p = 2*j`` lives in low nibble ``packed[..., j] & 0xF``
      - odd transition ``p = 2*j + 1`` lives in high nibble ``packed[..., j] >> 4``
    Exact sliding-window edge formula (initial state = 0):
      ``edge[p] = ((b[p-2] & 0x3) << 8) | (b[p-1] << 4) | b[p]``
    """
    orig_prefix = packed.shape[:-1]
    nb = packed.shape[-1]
    n_trans = nb * 2
    k = nb * 4
    pk = packed.reshape(-1, nb).to(torch.int32)
    b = torch.empty(pk.shape[0], n_trans, dtype=torch.int32, device=packed.device)
    b[:, 0::2] = pk & 0xF
    b[:, 1::2] = (pk >> 4) & 0xF

    b_m1 = F.pad(b[:, :-1], (1, 0), value=0)
    b_m2 = F.pad(b[:, :-2], (2, 0), value=0)
    edges = ((b_m2 & 0x3) << 8) | (b_m1 << 4) | b
    vals = lut[edges.long()].reshape(pk.shape[0], k)
    sr = s_rel_f8.reshape(pk.shape[0], k // group_size).float().repeat_interleave(group_size, dim=-1)
    sc = s_channel.reshape(pk.shape[0], 1).float()
    return (vals * (sr * sc)).reshape(*orig_prefix, k).to(torch.bfloat16)


if triton is not None:
    @triton.jit
    def _unpack_qtip_rotated_kernel(
        PK_ptr,
        SR_ptr,
        SC_ptr,
        LUT_ptr,
        OUT_ptr,
        N_TOTAL,
        K: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
    ):
        row = tl.program_id(0)
        b_blk = tl.program_id(1)
        nb = K // 4
        if row >= N_TOTAL:
            return
        j = b_blk * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES)
        mask = j < nb
        row_pk = PK_ptr + row * nb

        cur_b = tl.load(row_pk + j, mask=mask, other=0).to(tl.int32)
        prev_b = tl.load(row_pk + j - 1, mask=mask & (j >= 1), other=0).to(tl.int32)

        b_even = cur_b & 0xF
        b_odd = (cur_b >> 4) & 0xF
        prev_even = prev_b & 0xF
        prev_odd = (prev_b >> 4) & 0xF

        # p = 2*j (even): b[p-2] = prev_even, b[p-1] = prev_odd, b[p] = b_even
        e_even = ((prev_even & 0x3) << 8) | (prev_odd << 4) | b_even
        # p = 2*j + 1 (odd): b[p-2] = prev_odd, b[p-1] = b_even, b[p] = b_odd
        e_odd = ((prev_odd & 0x3) << 8) | (b_even << 4) | b_odd

        v0 = tl.load(LUT_ptr + e_even * 2, mask=mask, other=0.0)
        v1 = tl.load(LUT_ptr + e_even * 2 + 1, mask=mask, other=0.0)
        v2 = tl.load(LUT_ptr + e_odd * 2, mask=mask, other=0.0)
        v3 = tl.load(LUT_ptr + e_odd * 2 + 1, mask=mask, other=0.0)

        # Since GROUP_SIZE is a multiple of 4 (64), all 4 weights in byte j share the same scale group!
        ng = K // GROUP_SIZE
        gid = (j * 4) // GROUP_SIZE
        sr = tl.load(SR_ptr + row * ng + gid, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(SC_ptr + row).to(tl.float32)
        scale = sr * sc

        out_base = OUT_ptr + row * K + j * 4
        tl.store(out_base + 0, (v0 * scale).to(tl.bfloat16), mask=mask)
        tl.store(out_base + 1, (v1 * scale).to(tl.bfloat16), mask=mask)
        tl.store(out_base + 2, (v2 * scale).to(tl.bfloat16), mask=mask)
        tl.store(out_base + 3, (v3 * scale).to(tl.bfloat16), mask=mask)


def unpack_qtip_rotated_triton(
    packed: torch.Tensor,
    s_rel_f8: torch.Tensor,
    s_channel: torch.Tensor,
    lut: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    assert triton is not None and packed.is_cuda
    nb = packed.shape[-1]
    k = nb * 4
    n_total = packed.numel() // nb
    out = torch.empty((*packed.shape[:-1], k), dtype=torch.bfloat16, device=packed.device)
    block_bytes = 64
    grid = (n_total, triton.cdiv(nb, block_bytes))
    _unpack_qtip_rotated_kernel[grid](
        packed.contiguous(),
        s_rel_f8.contiguous(),
        s_channel.contiguous(),
        lut.contiguous(),
        out,
        n_total,
        K=k,
        GROUP_SIZE=group_size,
        BLOCK_BYTES=block_bytes,
        num_warps=4,
    )
    return out


_QTIP_PRED_STATES: dict[str, torch.Tensor] = {}


def _get_pred_states(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _QTIP_PRED_STATES:
        ns = torch.arange(64, device=device, dtype=torch.long).unsqueeze(1)
        k = torch.arange(16, device=device, dtype=torch.long).unsqueeze(0)
        _QTIP_PRED_STATES[key] = ((k << 2) | (ns >> 4)).contiguous()
    return _QTIP_PRED_STATES[key]


def _viterbi_encode_block(
    w_scaled: torch.Tensor,
    lut: torch.Tensor,
    init_state: torch.Tensor,
    prev_dp: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched GPU Viterbi encoder for ``w_scaled [N, 2*T]`` (L=10, S=64, V=2, R=2).

    Returns ``(nibbles [N, T] int32, deq_scaled [N, 2*T] fp32, end_state [N] long, dp [N, 64] fp32)``.
    """
    n, two_t = w_scaled.shape
    t_steps = two_t // 2
    dev = w_scaled.device
    pred_states = _get_pred_states(dev)  # [64, 4]
    lut0 = lut[:, 0].view(1, 1024)
    lut1 = lut[:, 1].view(1, 1024)
    ns_arange = torch.arange(64, device=dev, dtype=torch.long)

    if prev_dp is None:
        dp = torch.full((n, 64), float("inf"), device=dev, dtype=torch.float32)
        dp.scatter_(1, init_state.unsqueeze(1), 0.0)
    else:
        dp = prev_dp

    bp = torch.empty((n, t_steps, 64), device=dev, dtype=torch.uint8)
    w_pairs = w_scaled.view(n, t_steps, 2)
    # Pre-shape pred_states for batched index: dp[:, pred_states] -> [N, 64, 4]
    for step in range(t_steps):
        w0 = w_pairs[:, step, 0:1]
        w1 = w_pairs[:, step, 1:2]
        # Edge cost [N, 1024] == [N, 16, 64] (since edge = k*64 + ns), permute -> [N, 64, 16]
        ec = ((w0 - lut0).square() + (w1 - lut1).square()).view(n, 16, 64).transpose(1, 2)
        # Transition cost from 16 predecessors of each next_state
        cand = dp[:, pred_states] + ec  # [N, 64, 16]
        dp, best_k = cand.min(dim=-1)
        bp[:, step] = best_k.to(torch.uint8)

    # Backtrack from best ending state inside this block
    cur_s = dp.argmin(dim=-1)  # [N]
    end_state = cur_s.clone()
    row_idx = torch.arange(n, device=dev, dtype=torch.long)
    nibbles = torch.empty((n, t_steps), device=dev, dtype=torch.int32)
    edges_out = torch.empty((n, t_steps), device=dev, dtype=torch.long)
    for step in range(t_steps - 1, -1, -1):
        b_step = cur_s & 0xF
        k_step = bp[row_idx, step, cur_s].long()
        edge = (k_step << 6) | cur_s
        nibbles[:, step] = b_step
        edges_out[:, step] = edge
        cur_s = (k_step << 2) | (cur_s >> 4)

    deq = lut[edges_out].reshape(n, two_t)
    return nibbles, deq, end_state, dp


def quantize_qtip_tcq(
    w: torch.Tensor,
    lut: torch.Tensor,
    h_inv: torch.Tensor | None = None,
    convrot_gs: int = 256,
    group_size: int = 64,
    block_cols: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize ``[N, K]`` to QTIP TCQ 2-bit (2.125 bpw) with optional block-32 Schur Hessian LDLQ.

    Returns ``(packed [N, K//4] u8, s_rel_f8 [N, K//64] fp8, s_channel [N] fp32, q_rot [N, K] fp32)``.
    """
    n, k = w.shape
    assert k % 4 == 0 and k % group_size == 0 and block_cols % 4 == 0
    dev = w.device
    w_rot = rotate_right(w.float(), convrot_gs)
    row_rms, s_rel_f8, s_rel, scale_full = _compute_row_and_fp8_group_scales(w_rot, group_size)

    n_trans = k // 2
    nibbles_all = torch.empty((n, n_trans), device=dev, dtype=torch.int32)
    q_rot = torch.empty_like(w_rot)

    if h_inv is None:
        init_s = torch.zeros(n, device=dev, dtype=torch.long)
        nibbles_all, deq, _, _ = _viterbi_encode_block(w_rot / scale_full, lut, init_s)
        q_rot = deq * scale_full
    else:
        w_work = w_rot.clone()
        cur_state = torch.zeros(n, device=dev, dtype=torch.long)
        for j in range(0, k, block_cols):
            j2 = min(j + block_cols, k)
            sc_b = scale_full[:, j:j2]
            wb = w_work[:, j:j2]
            nib_b, deq_b, cur_state, _ = _viterbi_encode_block(wb / sc_b, lut, cur_state)
            qb = deq_b * sc_b
            nibbles_all[:, j // 2 : j2 // 2] = nib_b
            q_rot[:, j:j2] = qb
            if j2 < k:
                upd = torch.linalg.solve(h_inv[j:j2, j:j2], h_inv[j:j2, j2:])
                w_work[:, j2:].addmm_(wb - qb, upd, beta=1.0, alpha=-1.0)

    packed = (nibbles_all[:, 0::2] | (nibbles_all[:, 1::2] << 4)).to(torch.uint8).contiguous()
    return packed, s_rel_f8.contiguous(), row_rms.contiguous(), q_rot


# ---------------------------------------------------------------------------
# Baselines: W4A8 int, QuIP# E8P 2-bit, and 1-bit LDLQ (for Dynamic {1,2,4}-bit)
# ---------------------------------------------------------------------------

def quantize_w4a8_rot(w: torch.Tensor, convrot_gs: int = 256, group_size: int = 16) -> torch.Tensor:
    """Exact LatentFlow ``ComfyGroupedA8(4)`` rotated reconstruction (~4.50 bpw)."""
    from latentflow.engine.model_tools.grids import ComfyGroupedA8

    g = ComfyGroupedA8(4)
    stored, _ = g.quantize_chunked(w.detach().cpu(), w.device)
    q = stored.tensors["weight"].to(w.device)
    sr = stored.tensors["weight_s_rel"].to(w.device)
    sc = stored.tensors["weight_s_channel"].to(w.device)
    cb = stored.tensors["weight_codebook"].to(w.device).float()
    from comfy_kitchen.backends.eager import w4a8_int8
    from comfy_kitchen.tensor.w4a8_packed import _unpack_codes

    n, k = w.shape
    codes = _unpack_codes(q, k, 4)
    levels = w4a8_int8._grid_levels(cb, sr)
    back = torch.gather(levels, -1, codes.reshape(n, k // group_size, group_size).long()).reshape(n, k)
    return (back.float() * sc.float().unsqueeze(-1)).contiguous()


def build_e8p_codebook(device: torch.device, seed: int = 42, n_samples: int = 400_000, iters: int = 25) -> torch.Tensor:
    from latentflow.engine.model_tools.grids import _get_e8p_codebook

    return _get_e8p_codebook(device)


def quantize_e8p_octets(
    w_oct: torch.Tensor, cb: torch.Tensor, cb_norm2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    orig = w_oct.shape
    wf = w_oct.reshape(-1, 8).float()
    sgn = wf < 0
    scores = wf.abs() @ cb.T - cb_norm2
    idx = scores.argmax(dim=-1)
    mag = cb[idx]
    deq = torch.where(sgn, -mag, mag)
    shifts = torch.arange(8, device=wf.device, dtype=torch.uint8)
    sbyte = (sgn.to(torch.uint8) << shifts).sum(dim=-1).to(torch.uint8)
    return idx.to(torch.uint8).reshape(orig[:-1]), sbyte.reshape(orig[:-1]), deq.reshape(orig)


def quantize_quip_e8p_rot(
    w: torch.Tensor,
    cb: torch.Tensor,
    h_inv: torch.Tensor | None = None,
    convrot_gs: int = 256,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n, k = w.shape
    dev = w.device
    w_rot = rotate_right(w.float(), convrot_gs)
    cb_norm2 = 0.5 * (cb * cb).sum(dim=-1)
    row_rms, s_rel_f8, s_rel, scale_full = _compute_row_and_fp8_group_scales(w_rot, group_size)

    if h_inv is None:
        idx, sgn, deq = quantize_e8p_octets((w_rot / scale_full).reshape(n, k // 8, 8), cb, cb_norm2)
        q_rot = deq.reshape(n, k) * scale_full
        return idx, sgn, s_rel_f8, row_rms, q_rot

    idx_out = torch.empty(n, k // 8, dtype=torch.uint8, device=dev)
    sgn_out = torch.empty(n, k // 8, dtype=torch.uint8, device=dev)
    q_rot = torch.empty_like(w_rot)
    w_work = w_rot.clone()
    for j in range(0, k, 8):
        j2 = j + 8
        gid = j // group_size
        sc_b = (row_rms * s_rel[:, gid]).unsqueeze(-1)
        wb = w_work[:, j:j2]
        ib, sb, deq_b = quantize_e8p_octets((wb / sc_b).unsqueeze(1), cb, cb_norm2)
        qb = deq_b.squeeze(1) * sc_b
        idx_out[:, j // 8] = ib.squeeze(1)
        sgn_out[:, j // 8] = sb.squeeze(1)
        q_rot[:, j:j2] = qb
        if j2 < k:
            upd = torch.linalg.solve(h_inv[j:j2, j:j2], h_inv[j:j2, j2:])
            w_work[:, j2:].addmm_(wb - qb, upd, beta=1.0, alpha=-1.0)
    return idx_out, sgn_out, s_rel_f8, row_rms, q_rot


def quantize_1bit_ldlq_rot(
    w: torch.Tensor,
    h_inv: torch.Tensor | None = None,
    convrot_gs: int = 256,
    group_size: int = 64,
) -> torch.Tensor:
    """1.125 bpw signed binary quantizer ({-c, +c} * FP8 group-64 * row RMS) with block-8 Hessian LDLQ."""
    n, k = w.shape
    w_rot = rotate_right(w.float(), convrot_gs)
    # Optimal Gaussian 1-bit Lloyd-Max constant is sqrt(2/pi) ≈ 0.797885
    c_opt = math.sqrt(2.0 / math.pi)
    row_rms, _, s_rel, scale_full = _compute_row_and_fp8_group_scales(w_rot, group_size)
    if h_inv is None:
        return torch.where(w_rot >= 0, c_opt, -c_opt) * scale_full
    w_work = w_rot.clone()
    q_rot = torch.empty_like(w_rot)
    for j in range(0, k, 8):
        j2 = j + 8
        gid = j // group_size
        sc_b = (row_rms * s_rel[:, gid]).unsqueeze(-1) * c_opt
        wb = w_work[:, j:j2]
        qb = torch.where(wb >= 0, sc_b, -sc_b)
        q_rot[:, j:j2] = qb
        if j2 < k:
            upd = torch.linalg.solve(h_inv[j:j2, j:j2], h_inv[j:j2, j2:])
            w_work[:, j2:].addmm_(wb - qb, upd, beta=1.0, alpha=-1.0)
    return q_rot


def _metrics(y_q: torch.Tensor, y_ref: torch.Tensor) -> tuple[float, float, float]:
    diff = (y_q.float() - y_ref.float()).norm()
    ref_n = y_ref.float().norm().clamp(min=1e-12)
    l2 = float((diff / ref_n).item())
    snr = -20.0 * math.log10(max(l2, 1e-9))
    cos = float(F.cosine_similarity(y_q.float().flatten(), y_ref.float().flatten(), dim=0).item())
    return l2, snr, cos


def _proj_gib(bpw: float) -> float:
    # ~448B MoE params + ~18 GiB dense/attention/audio intact W4A8
    return 448.0 * (bpw / 8.0) + 18.0


# ---------------------------------------------------------------------------
# Unpack verification & RTX 5090 / Blackwell latency shootout
# ---------------------------------------------------------------------------

def verify_and_bench_unpack(node_dir: Path, device: torch.device) -> dict:
    sys.path.insert(0, str(node_dir.expanduser().resolve()))
    from backend.w4a8_ops import _unpack_quip_e8p_rotated_triton, _unpack_w4a8_rotated_triton  # type: ignore

    lut = build_qtip_lut(device)
    cb_e8p = build_e8p_codebook(device)
    assert abs(float(lut.mean())) < 1e-4 and abs(float(lut.std()) - 1.0) < 1e-2, f"Bad LUT stats: {lut.mean()}, {lut.std()}"

    # Test QTIP unpack boundary parity (p=0, 1, 2, ..., K//2 - 1) on E=4, N=32, K=512
    torch.manual_seed(7)
    w_test = torch.randn(128, 512, device=device) * (1.0 / math.sqrt(512))
    pk, sr, sc, q_ref = quantize_qtip_tcq(w_test, lut, h_inv=None, convrot_gs=256, group_size=64)
    pk3 = pk.view(4, 32, 128)
    sr3 = sr.view(4, 32, 8)
    sc3 = sc.view(4, 32)
    ref_pt = decode_qtip_pytorch(pk3, sr3, sc3, lut, group_size=64)
    got_tr = unpack_qtip_rotated_triton(pk3, sr3, sc3, lut, group_size=64)
    assert torch.equal(got_tr, ref_pt), f"QTIP Triton mismatch! max_diff={(got_tr.float()-ref_pt.float()).abs().max()}"
    max_q_err = float((ref_pt.float() - q_ref.view(4, 32, 512)).abs().max())
    assert max_q_err < 0.02, f"QTIP encoder vs decoder mismatch: {max_q_err}"
    print(f"[QTIP] Triton unpack BIT-EXACT (torch.equal=True, enc/dec max_err={max_q_err:.5f})", flush=True)

    # Speed benchmark on real MAGI-2 bank shapes: 64x512x512 and 64x512x2048
    results = {}
    for label, (E, N, K) in [("64x512x512", (64, 512, 512)), ("64x512x2048", (64, 512, 2048))]:
        q_w4 = torch.randint(-128, 127, (E, N, K // 2), dtype=torch.int8, device=device)
        sr_w4 = torch.rand(E, N, K // 16, dtype=torch.bfloat16, device=device) + 0.5
        sc_w4 = torch.rand(E, N, dtype=torch.bfloat16, device=device) * 0.01
        cb16 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=device)

        idx_e = torch.randint(0, 255, (E, N, K // 8), dtype=torch.uint8, device=device)
        sgn_e = torch.randint(0, 255, (E, N, K // 8), dtype=torch.uint8, device=device)
        sr_2 = (torch.rand(E, N, K // 64, device=device) + 0.2).to(torch.float8_e4m3fn)
        sc_2 = torch.rand(E, N, dtype=torch.float32, device=device) * 0.01
        pk_q = torch.randint(0, 255, (E, N, K // 4), dtype=torch.uint8, device=device)

        for _ in range(5):
            _unpack_w4a8_rotated_triton(q_w4, sr_w4, sc_w4, cb16, group_size=16)
            _unpack_quip_e8p_rotated_triton(idx_e, sgn_e, sr_2, sc_2, cb_e8p, group_size=64)
            unpack_qtip_rotated_triton(pk_q, sr_2, sc_2, lut, group_size=64)
        torch.cuda.synchronize()
        iters = 30

        def _time(fn) -> float:
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / iters

        ms_w4 = _time(lambda: _unpack_w4a8_rotated_triton(q_w4, sr_w4, sc_w4, cb16, group_size=16))
        ms_e8p = _time(lambda: _unpack_quip_e8p_rotated_triton(idx_e, sgn_e, sr_2, sc_2, cb_e8p, group_size=64))
        ms_qtip = _time(lambda: unpack_qtip_rotated_triton(pk_q, sr_2, sc_2, lut, group_size=64))
        results[label] = {"w4a8_ms": round(ms_w4, 4), "quip_e8p_ms": round(ms_e8p, 4), "qtip_ms": round(ms_qtip, 4)}
        print(
            f"[UNPACK {label}] W4A8={ms_w4:.3f} ms | QuIP# E8P={ms_e8p:.3f} ms | QTIP TCQ={ms_qtip:.3f} ms "
            f"(QTIP vs E8P: {ms_e8p/ms_qtip:.2f}x, vs W4: {ms_w4/ms_qtip:.2f}x)",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# End-to-end head shootout (works for both synthetic verify and real BF16!)
# ---------------------------------------------------------------------------

def run_head_shootout(
    label: str,
    w_gu_head: torch.Tensor,   # [E, 2*F, D] FP32/BF16 on CPU
    w_dn_head: torch.Tensor,   # [E, D, F] FP32/BF16 on CPU
    x_cal: torch.Tensor,       # [N_cal, D] FP32/BF16
    x_eval: torch.Tensor,      # [N_eval, D] FP32/BF16
    ids_eval: torch.Tensor,    # [N_eval, top_k] long
    probs_eval: torch.Tensor,  # [N_eval, top_k] FP32
    expert_probs: torch.Tensor,  # [E] FP32 router energy ranking
    device: torch.device,
    lut: torch.Tensor,
    cb_e8p: torch.Tensor,
    h_gu_global: torch.Tensor | None = None,
    h_dn_global: torch.Tensor | None = None,
    ids_cal: torch.Tensor | None = None,
) -> dict:
    E, two_f, D = w_gu_head.shape
    F_dim = two_f // 2
    dev = device

    x_cal_d = x_cal.to(dev, torch.float32)
    x_eval_d = x_eval.to(dev, torch.float32)
    x_eval_rot_gu = rotate_right(x_eval_d, 256)
    ids_eval_d = ids_eval.to(dev, torch.long)
    probs_eval_d = probs_eval.to(dev, torch.float32)

    # Strictly out-of-sample calibration Hessians
    if h_gu_global is not None:
        h_gu = h_gu_global.to(dev, torch.float32)
    else:
        h_gu = (x_cal_d.T @ x_cal_d) / float(max(1, x_cal_d.shape[0]))
    h_inv_gu = build_h_inv(h_gu, 256, damping=0.01)

    # Compute exact BF16 reference head output on eval tokens AND exact BF16 post-SwiGLU H_dn on cal tokens
    print(f"[{label}] Computing BF16 reference & real post-SwiGLU H_dn over E={E} experts...", flush=True)
    y_ref = torch.zeros_like(x_eval_d)
    h_dn_acc = torch.zeros((F_dim, F_dim), device=dev, dtype=torch.float32)
    dn_cnt = 0

    flat_eval_ids = ids_eval_d.flatten()
    eval_tok_idx = torch.arange(x_eval_d.shape[0], device=dev).unsqueeze(1).expand_as(ids_eval_d).flatten()
    eval_wts = probs_eval_d.flatten()

    if ids_cal is not None:
        ids_cal_d = ids_cal.to(dev, torch.long)
        flat_cal_ids = ids_cal_d.flatten()
        cal_tok_idx = torch.arange(x_cal_d.shape[0], device=dev).unsqueeze(1).expand_as(ids_cal_d).flatten()
    else:
        flat_cal_ids = None
        cal_tok_idx = None

    # Pre-group token indices per expert for O(E) fast evaluation
    eval_groups: list[tuple[torch.Tensor, torch.Tensor]] = []
    cal_groups: list[torch.Tensor | None] = []
    for e in range(E):
        m = flat_eval_ids == e
        eval_groups.append((eval_tok_idx[m], eval_wts[m]))
        if flat_cal_ids is not None and cal_tok_idx is not None:
            mc = flat_cal_ids == e
            cal_groups.append(cal_tok_idx[mc] if mc.any() else None)
        else:
            cal_groups.append(None)

    for e in range(E):
        w_gu_e = w_gu_head[e].to(dev, torch.float32)
        w_dn_e = w_dn_head[e].to(dev, torch.float32)
        t_idx, wts = eval_groups[e]
        if t_idx.numel() > 0:
            gu = x_eval_d.index_select(0, t_idx) @ w_gu_e.T
            hid = swiglu7(gu)
            out_e = hid @ w_dn_e.T
            y_ref.index_add_(0, t_idx, out_e * wts.unsqueeze(-1))
        ct = cal_groups[e]
        if ct is not None and ct.numel() > 0:
            # Cap per-expert cal rows to 64 so H_dn stays fast and balanced across all 256 experts
            if ct.numel() > 64:
                ct = ct[:64]
            hid_c = swiglu7(x_cal_d.index_select(0, ct) @ w_gu_e.T)
            h_dn_acc.addmm_(hid_c.T, hid_c)
            dn_cnt += int(hid_c.shape[0])

    if h_dn_global is not None and dn_cnt < 512:
        h_dn = h_dn_global.to(dev, torch.float32)
    else:
        h_dn = h_dn_acc / float(max(1, dn_cnt))
    h_inv_dn = build_h_inv(h_dn, 256, damping=0.01)

    # Dynamic {1,2,4}-bit tier assignment from real calibration router energy
    order = torch.argsort(expert_probs.float(), descending=True)
    n_top = max(1, int(round(0.15 * E)))
    n_mid = max(1, int(round(0.50 * E)))
    dyn_tier = torch.zeros(E, dtype=torch.int8)  # 0=1bit, 1=2bit, 2=4bit
    dyn_tier[order[:n_top]] = 2
    dyn_tier[order[n_top : n_top + n_mid]] = 1
    avg_dyn_bpw = float((dyn_tier == 2).sum() * 4.50 + (dyn_tier == 1).sum() * 2.125 + (dyn_tier == 0).sum() * 1.125) / E

    # Evaluate each method in a SINGLE streaming pass over E experts so we never hold 5 copies of 256 experts in VRAM!
    methods = [
        ("W4A8 int (gs=16)", 4.500),
        ("QuIP# E8P 2-bit (data-free)", 2.125),
        ("QuIP# E8P 2-bit + Hessian", 2.125),
        ("QTIP TCQ 2-bit (data-free)", 2.125),
        ("QTIP TCQ 2-bit + Hessian", 2.125),
        ("Dynamic {1,2,4}-bit (QTIP)", avg_dyn_bpw),
        ("Dynamic {1,2,4}-bit (E8P)", avg_dyn_bpw),
    ]
    y_acc = {name: torch.zeros_like(x_eval_d) for name, _ in methods}
    gu_err_sq = {name: 0.0 for name, _ in methods}
    dn_err_sq = {name: 0.0 for name, _ in methods}
    gu_norm_sq = 0.0
    dn_norm_sq = 0.0
    t_method = {name: 0.0 for name, _ in methods}

    t_all = time.time()
    for e in range(E):
        t_idx, wts = eval_groups[e]
        has_eval = t_idx.numel() > 0
        x_rot_e = x_eval_rot_gu.index_select(0, t_idx) if has_eval else None

        w_gu_e = w_gu_head[e].to(dev, torch.float32)
        w_dn_e = w_dn_head[e].to(dev, torch.float32)
        w_gu_rot = rotate_right(w_gu_e, 256)
        w_dn_rot = rotate_right(w_dn_e, 256)
        gu_norm_sq += float(w_gu_rot.square().sum().item())
        dn_norm_sq += float(w_dn_rot.square().sum().item())

        def _eval_pair(name: str, q_gu: torch.Tensor, q_dn: torch.Tensor) -> None:
            gu_err_sq[name] += float((q_gu - w_gu_rot).square().sum().item())
            dn_err_sq[name] += float((q_dn - w_dn_rot).square().sum().item())
            if has_eval and x_rot_e is not None:
                gu_out = x_rot_e @ q_gu.T
                hid = swiglu7(gu_out)
                hid_rot = rotate_right(hid, 256)
                out_e = hid_rot @ q_dn.T
                y_acc[name].index_add_(0, t_idx, out_e * wts.unsqueeze(-1))

        # 1. W4A8
        t0 = time.perf_counter()
        q_gu_w4 = quantize_w4a8_rot(w_gu_e, 256, 16)
        q_dn_w4 = quantize_w4a8_rot(w_dn_e, 256, 16)
        t_method["W4A8 int (gs=16)"] += time.perf_counter() - t0
        _eval_pair("W4A8 int (gs=16)", q_gu_w4, q_dn_w4)

        # 2. QuIP# E8P data-free
        t0 = time.perf_counter()
        _, _, _, _, q_gu_e8df = quantize_quip_e8p_rot(w_gu_e, cb_e8p, h_inv=None)
        _, _, _, _, q_dn_e8df = quantize_quip_e8p_rot(w_dn_e, cb_e8p, h_inv=None)
        t_method["QuIP# E8P 2-bit (data-free)"] += time.perf_counter() - t0
        _eval_pair("QuIP# E8P 2-bit (data-free)", q_gu_e8df, q_dn_e8df)
        del q_gu_e8df, q_dn_e8df

        # 3. QuIP# E8P + Hessian LDLQ
        t0 = time.perf_counter()
        _, _, _, _, q_gu_e8h = quantize_quip_e8p_rot(w_gu_e, cb_e8p, h_inv=h_inv_gu)
        _, _, _, _, q_dn_e8h = quantize_quip_e8p_rot(w_dn_e, cb_e8p, h_inv=h_inv_dn)
        t_method["QuIP# E8P 2-bit + Hessian"] += time.perf_counter() - t0
        _eval_pair("QuIP# E8P 2-bit + Hessian", q_gu_e8h, q_dn_e8h)

        # 4. QTIP TCQ data-free
        t0 = time.perf_counter()
        _, _, _, q_gu_qtdf = quantize_qtip_tcq(w_gu_e, lut, h_inv=None)
        _, _, _, q_dn_qtdf = quantize_qtip_tcq(w_dn_e, lut, h_inv=None)
        t_method["QTIP TCQ 2-bit (data-free)"] += time.perf_counter() - t0
        _eval_pair("QTIP TCQ 2-bit (data-free)", q_gu_qtdf, q_dn_qtdf)
        del q_gu_qtdf, q_dn_qtdf

        # 5. QTIP TCQ + Hessian LDLQ
        t0 = time.perf_counter()
        _, _, _, q_gu_qth = quantize_qtip_tcq(w_gu_e, lut, h_inv=h_inv_gu)
        _, _, _, q_dn_qth = quantize_qtip_tcq(w_dn_e, lut, h_inv=h_inv_dn)
        t_method["QTIP TCQ 2-bit + Hessian"] += time.perf_counter() - t0
        _eval_pair("QTIP TCQ 2-bit + Hessian", q_gu_qth, q_dn_qth)

        # 6 & 7. Dynamic {1,2,4}-bit (reusing already quantized 2-bit & 4-bit tensors!)
        tier = int(dyn_tier[e].item())
        if tier == 2:
            _eval_pair("Dynamic {1,2,4}-bit (QTIP)", q_gu_w4, q_dn_w4)
            _eval_pair("Dynamic {1,2,4}-bit (E8P)", q_gu_w4, q_dn_w4)
        elif tier == 1:
            _eval_pair("Dynamic {1,2,4}-bit (QTIP)", q_gu_qth, q_dn_qth)
            _eval_pair("Dynamic {1,2,4}-bit (E8P)", q_gu_e8h, q_dn_e8h)
        else:
            q_gu_1b = quantize_1bit_ldlq_rot(w_gu_e, h_inv=h_inv_gu)
            q_dn_1b = quantize_1bit_ldlq_rot(w_dn_e, h_inv=h_inv_dn)
            _eval_pair("Dynamic {1,2,4}-bit (QTIP)", q_gu_1b, q_dn_1b)
            _eval_pair("Dynamic {1,2,4}-bit (E8P)", q_gu_1b, q_dn_1b)
            del q_gu_1b, q_dn_1b

        del q_gu_w4, q_dn_w4, q_gu_e8h, q_dn_e8h, q_gu_qth, q_dn_qth
        if (e + 1) % 32 == 0 or (e + 1) == E:
            print(f"[{label}]   processed {e + 1}/{E} experts ({time.time() - t_all:.1f}s)", flush=True)

    print(f"\n=== {label} — End-to-End Head-0 MoE Out-of-Sample Shootout (E={E}, N_eval={x_eval.shape[0]}) ===")
    print(f"{'Method':32s} | {'bpw':>5s} | {'~482B':>9s} | {'gu_L2':>6s} | {'dn_L2':>6s} | {'out_L2':>6s} | {'SNR dB':>6s} | {'cosine':>7s} | {'q_s':>6s}")
    print("-" * 108)
    rows = []
    for name, bpw in methods:
        l2, snr, cos = _metrics(y_acc[name], y_ref)
        gu_l2 = math.sqrt(gu_err_sq[name] / max(gu_norm_sq, 1e-24))
        dn_l2 = math.sqrt(dn_err_sq[name] / max(dn_norm_sq, 1e-24))
        gib = _proj_gib(bpw)
        qs = t_method[name]
        print(f"{name:32s} | {bpw:5.3f} | {gib:5.1f} GiB | {gu_l2:6.4f} | {dn_l2:6.4f} | {l2:6.4f} | {snr:6.2f} | {cos:7.5f} | {qs:6.1f}")
        rows.append(
            {
                "method": name,
                "bpw": round(bpw, 4),
                "projected_gib": round(gib, 1),
                "gu_w_l2": round(gu_l2, 5),
                "dn_w_l2": round(dn_l2, 5),
                "out_l2": round(l2, 5),
                "snr_db": round(snr, 3),
                "cosine": round(cos, 6),
                "quant_s": round(qs, 2),
            }
        )
    return {"label": label, "num_experts": E, "n_cal": int(x_cal.shape[0]), "n_eval": int(x_eval.shape[0]), "results": rows}


def run_verify_only(node_dir: Path) -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA required"
    print(f"[VERIFY] GPU: {torch.cuda.get_device_name(0)}", flush=True)
    unpack = verify_and_bench_unpack(node_dir, dev)

    # Synthetic 16-expert head with real MAGI-2 dimensions (D=512, F=2048) + 35x outlier tokens!
    torch.manual_seed(42)
    E, D, F_dim, T = 16, 512, 2048, 512
    top_k = 4
    w_gu = torch.randn(E, 2 * F_dim, D, dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
    w_dn = torch.randn(E, D, F_dim, dtype=torch.bfloat16) * (1.0 / math.sqrt(F_dim))

    u = torch.randn(D, 32)
    x = torch.randn(T, D) * 0.4 + (torch.randn(T, 32) @ u.T) * 0.5
    x[torch.randperm(T)[:6]] *= 35.0  # audio/text outlier tokens

    # Power-law router logits so Dynamic {1,2,4}-bit gets realistic hot/warm/cold split
    router_bias = torch.linspace(2.0, -2.0, E)
    scores = torch.sigmoid(torch.randn(T, E) + router_bias)
    probs, ids = scores.topk(top_k, dim=-1)
    probs = F.normalize(probs, p=1, dim=-1) * 5.16
    ep = torch.zeros(E)
    ep.scatter_add_(0, ids.flatten(), probs.flatten())

    lut = build_qtip_lut(dev)
    cb_e8p = build_e8p_codebook(dev)
    report = run_head_shootout(
        "SYNTH-RTX5090 (E=16, D=512, F=2048)",
        w_gu, w_dn,
        x[: T // 2], x[T // 2 :],
        ids[T // 2 :], probs[T // 2 :],
        ep, dev, lut, cb_e8p,
        ids_cal=ids[: T // 2],
    )
    report["unpack_bench"] = unpack
    print("\n[VERIFY] ALL CHECKS PASSED!", flush=True)
    return 0


def run_pod_real_bf16(args) -> int:
    from safetensors import safe_open

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA required"
    print(f"[PILOT-REAL] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    unpack = verify_and_bench_unpack(args.node_dir, dev)
    lut = build_qtip_lut(dev)
    cb_e8p = build_e8p_codebook(dev)

    shard_map = {
        2: "model-00004-of-00041.safetensors",
        20: "model-00022-of-00041.safetensors",
    }
    layers = [int(s.strip()) for s in args.layers.split(",") if s.strip()]
    all_reports = {"gpu": torch.cuda.get_device_name(0), "unpack_bench": unpack, "layers": []}

    for li in layers:
        shard_path = args.raw_dir / shard_map[li]
        h_path = args.hessian_dir / f"layer_{li:02d}.safetensors"
        act_path = args.hessian_dir / f"pilot_acts_layer_{li:02d}.safetensors"
        for p in (shard_path, h_path, act_path):
            if not p.is_file():
                raise FileNotFoundError(f"Missing required pilot file: {p}")

        print(f"\n[PILOT-REAL] Loading Layer {li} Head 0 (256 real BF16 experts) from {shard_path.name}...", flush=True)
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            gu_key = f"block.layers.{li}.mlp.moe_mlp.W_gate_up"
            dn_key = f"block.layers.{li}.mlp.moe_mlp.W_down"
            w_gu_h0 = f.get_slice(gu_key)[:256].contiguous()
            w_dn_h0 = f.get_slice(dn_key)[:256].contiguous()
        with safe_open(str(h_path), framework="pt", device="cpu") as f:
            h_gu_all = f.get_tensor("H_gu")
            h_dn_all = f.get_tensor("H_dn") if "H_dn" in f.keys() else None
            e_probs_all = f.get_tensor("expert_probs") if "expert_probs" in f.keys() else f.get_tensor("expert_hits").float()
        with safe_open(str(act_path), framework="pt", device="cpu") as f:
            x_h0 = f.get_tensor("X_heads")[:, 0, :].contiguous()
            ids_h0 = f.get_tensor("ids")[0].long().contiguous()
            probs_h0 = f.get_tensor("probs")[0].float().contiguous()

        n_tok = int(x_h0.shape[0])
        mid = n_tok // 2
        rep = run_head_shootout(
            f"REAL-BF16 Layer {li:02d} Head 0",
            w_gu_h0, w_dn_h0,
            x_h0[:mid], x_h0[mid:],
            ids_h0[mid:], probs_h0[mid:],
            e_probs_all[0], dev, lut, cb_e8p,
            h_gu_global=None,  # keep strictly out-of-sample vs x_h0[mid:]
            h_dn_global=h_dn_all,
            ids_cal=ids_h0[:mid],
        )
        all_reports["layers"].append(rep)
        del w_gu_h0, w_dn_h0, h_gu_all, h_dn_all, x_h0
        gc.collect()
        torch.cuda.empty_cache()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(all_reports, indent=2))
    print(f"\n[PILOT-REAL] Saved full results -> {args.out_json}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="4-way real-BF16 MAGI-2 MoE quantization pilot.")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--run-pod", action="store_true")
    ap.add_argument("--node-dir", type=Path, default=Path("/home/alissonerdx/ComfyUI-MAGI2-W4A8"))
    ap.add_argument("--layers", type=str, default="2,20")
    ap.add_argument("--hessian-dir", type=Path, default=Path("/app/workspace/magi2_hessians"))
    ap.add_argument("--raw-dir", type=Path, default=Path("/app/workspace/quant_pilot/raw_bf16"))
    ap.add_argument("--out-json", type=Path, default=Path("/app/workspace/quant_pilot/pilot_results.json"))
    args = ap.parse_args()

    # Ensure LatentFlow backend is importable for exact ComfyGroupedA8 / ComfyQuipE8P
    for cand in (Path("/home/alissonerdx/LatentFlow/backend"), Path("/app/backend")):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))

    if args.verify_only:
        return run_verify_only(args.node_dir)
    if args.run_pod:
        return run_pod_real_bf16(args)
    ap.error("Pass --verify-only or --run-pod")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
