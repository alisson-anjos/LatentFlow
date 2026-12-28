#!/usr/bin/env python3
"""Real-activation Hessian, router-energy, and pilot-token collector for MAGI-2 MoE quantization.

Runs a short calibration pass over diverse audiovisual prompts on Pod 68570630 and saves:
- ``layer_XX.safetensors`` (for every MoE layer 2..37):
    * ``H_gu[16, 512, 512]`` FP32 — unrotated input Gram matrix (X^T X / N) per head for W_gate_up
    * ``H_dn[2048, 2048]`` FP32 — unrotated post-SwiGLU Gram matrix (Z^T Z / M) for W_down
    * ``expert_hits[16, 256]`` int64 — routing hit counts per (head, expert)
    * ``expert_probs[16, 256]`` FP32 — cumulative router probability mass per (head, expert)
- ``pilot_acts_layer_XX.safetensors`` (for ``--pilot-layers``, default ``2,20``):
    * ``X_heads[N_tok, 16, 512]`` BF16 — evenly subsampled real tokens across prompts/steps/modalities
    * ``ids[16, N_tok, top_k]`` int16 — router top-k expert IDs for those tokens
    * ``probs[16, N_tok, top_k]`` FP16 — router top-k weights for those tokens
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

CALIB_PROMPTS = [
    "A photorealistic medium shot of a chef stir-frying noodles over roaring wok flames at a night market, speaking warmly in English as steam rises.",
    "A cinematic tracking shot of a red fox trotting across fresh snow beside a misty pine forest at golden sunrise with soft wind and crunching footsteps.",
    "Two knights clashing broadswords in a stormy ruined courtyard, sparks flying, rain pounding stone, dramatic battle shouts.",
    "A close-up of a young woman playing acoustic guitar beside a sunlit cafe window, humming softly with ambient street noise.",
    "A sleek electric superbike racing through a rain-drenched neon highway overpass at night as a pursuit drone sweeps overhead.",
    "A coral reef teeming with glowing tropical fish and drifting manta rays, sunlit caustics rippling across blue water.",
    "A documentary shot of an elderly carpenter planing oak wood in a dusty sunlit workshop, curly shavings curling off the blade.",
    "An anime hero unleashing a bright blue energy beam across a rocky canyon with thunderous impact explosions and wind.",
]


def _resolve_tokenizer_dir(explicit: str) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            Path("/app/workspace/MAGI-2/ckpt/text_encoder"),
            Path("/app/workspace/models/text_encoder"),
        ]
    )
    for c in candidates:
        if c.is_dir() and (any(c.glob("tokenizer*.json")) or (c / "tokenizer.model").is_file()):
            return c
    raise FileNotFoundError(f"Could not locate Qwen tokenizer directory in: {[str(c) for c in candidates]}")


def _subsample_rows(x: torch.Tensor, max_rows: int) -> torch.Tensor:
    n = int(x.shape[0])
    if n <= max_rows:
        return x
    idx = torch.linspace(0, n - 1, steps=max_rows, device=x.device).round().long()
    return x.index_select(0, idx)


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect real MAGI-2 MoE activation Hessians + expert hits.")
    ap.add_argument("--node-dir", type=Path, default=Path("/app/workspace/ComfyUI-MAGI2-W4A8"))
    ap.add_argument("--magi2-dir", type=Path, default=Path("/app/workspace/MAGI-2"))
    ap.add_argument("--unet", type=Path, default=Path("/app/workspace/models/magi2_w4a8_int.safetensors"))
    ap.add_argument("--qwen-w4a8", type=Path, default=Path("/app/workspace/models/qwen3.5_27b_w4a8_int.safetensors"))
    ap.add_argument("--tokenizer-dir", type=str, default="")
    ap.add_argument("--out-dir", type=Path, default=Path("/app/workspace/magi2_hessians"))
    ap.add_argument("--n-prompts", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=352)
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--pilot-layers", type=str, default="2,20")
    ap.add_argument("--max-pilot-tokens", type=int, default=4096)
    ap.add_argument("--dn-rows-per-call", type=int, default=1024)
    ap.add_argument("--vram-cache-gb", type=float, default=60.0)
    ap.add_argument("--ram-cache-gb", type=float, default=75.0)
    args = ap.parse_args()

    tok_dir = _resolve_tokenizer_dir(args.tokenizer_dir)
    pilot_layers = {int(s.strip()) for s in args.pilot_layers.split(",") if s.strip()}
    total_calls = max(1, args.n_prompts * args.steps)
    toks_per_call = max(32, (args.max_pilot_tokens + total_calls - 1) // total_calls)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.node_dir.expanduser().resolve()))
    from backend import w4a8_ops  # type: ignore
    from backend.pipeline import SwapConfig, encode_text, ensure_magi2_imports, sample_latents  # type: ignore

    ensure_magi2_imports(args.magi2_dir)
    import inference.model.magi2 as magi2_mod  # type: ignore

    print(
        f"[HESSIAN] Config: n_prompts={args.n_prompts} steps={args.steps} seconds={args.seconds} "
        f"pilot_layers={sorted(pilot_layers)} toks_per_call={toks_per_call} tok_dir={tok_dir}",
        flush=True,
    )

    h_gu_sum: dict[int, torch.Tensor] = {}
    h_gu_cnt: dict[int, int] = {}
    h_dn_sum: dict[int, torch.Tensor] = {}
    h_dn_cnt: dict[int, int] = {}
    hits_by_layer: dict[int, torch.Tensor] = {}
    probs_by_layer: dict[int, torch.Tensor] = {}
    pilot_x: dict[int, list[torch.Tensor]] = {li: [] for li in pilot_layers}
    pilot_ids: dict[int, list[torch.Tensor]] = {li: [] for li in pilot_layers}
    pilot_probs: dict[int, list[torch.Tensor]] = {li: [] for li in pilot_layers}
    active_layer = [-1]
    swiglu_depth = [0]
    dn_rows_seen_this_call = [0]
    dn_budget_per_layer_call = max(256, int(args.dn_rows_per_call))

    orig_init = magi2_mod.Magi2Transformer.__init__
    orig_moe_mlp_fwd = magi2_mod.MultiHeadMoE.forward
    orig_swiglu_fast = w4a8_ops._swiglu7_fast
    orig_swiglu_ref = magi2_mod.swiglu7

    def _record_dn(z: torch.Tensor) -> None:
        li = active_layer[0]
        if li < 0 or z.dim() < 2:
            return
        remaining = dn_budget_per_layer_call - dn_rows_seen_this_call[0]
        if remaining <= 0:
            return
        zf = z.detach().reshape(-1, z.shape[-1])
        # Keep only valid W_down input width (2048 for MAGI-2)
        if zf.shape[-1] != 2048 or zf.shape[0] == 0:
            return
        sub = _subsample_rows(zf, min(remaining, 256)).float()
        dn_rows_seen_this_call[0] += int(sub.shape[0])
        gram = (sub.T @ sub).cpu()
        if li not in h_dn_sum:
            h_dn_sum[li] = gram
            h_dn_cnt[li] = int(sub.shape[0])
        else:
            h_dn_sum[li].add_(gram)
            h_dn_cnt[li] += int(sub.shape[0])

    def _hooked_swiglu_fast(pair: torch.Tensor) -> torch.Tensor:
        out = orig_swiglu_fast(pair)
        if active_layer[0] >= 0 and swiglu_depth[0] == 0:
            swiglu_depth[0] = 1
            try:
                _record_dn(out)
            finally:
                swiglu_depth[0] = 0
        return out

    def _hooked_swiglu_ref(pair: torch.Tensor) -> torch.Tensor:
        out = orig_swiglu_ref(pair)
        if active_layer[0] >= 0 and swiglu_depth[0] == 0:
            swiglu_depth[0] = 1
            try:
                _record_dn(out)
            finally:
                swiglu_depth[0] = 0
        return out

    def _tagged_init(self_m, *a, **kw):
        orig_init(self_m, *a, **kw)
        for li, lyr in enumerate(self_m.block.layers):
            if hasattr(lyr.mlp, "moe_mlp"):
                lyr.mlp.moe_mlp._magi2_layer_idx = li

    def _hooked_moe_mlp_fwd(self_moe, x: torch.Tensor) -> torch.Tensor:
        li = int(getattr(self_moe, "_magi2_layer_idx", -1))
        if li >= 0:
            with torch.inference_mode():
                s = x.shape[0]
                h_num = self_moe.num_heads
                e_num = self_moe.num_experts
                d_h = self_moe.d_head
                heads = x.detach().view(s, h_num, d_h)

                # Accumulate unrotated per-head Gram matrix H_gu = X^T X in FP32 on CPU
                # Subsample to max 4096 tokens per call if sequences are huge, keeping even coverage
                x_gram = _subsample_rows(heads, 4096).float()
                gram = torch.einsum("shd,she->hde", x_gram, x_gram).cpu()
                n_g = int(x_gram.shape[0])
                if li not in h_gu_sum:
                    h_gu_sum[li] = gram
                    h_gu_cnt[li] = n_g
                else:
                    h_gu_sum[li].add_(gram)
                    h_gu_cnt[li] += n_g

                # Route all tokens (fast GPU einsum) for exact hit counts & router probability energy
                if self_moe.padded_heads > h_num:
                    r_in = torch.cat(
                        [heads, heads.new_zeros(s, self_moe.padded_heads - h_num, d_h)], dim=1
                    )
                else:
                    r_in = heads
                probs, ids = self_moe._route(r_in)
                probs = probs[:h_num].float()
                ids = ids[:h_num]
                ids_flat = ids.reshape(h_num, -1)
                probs_flat = probs.reshape(h_num, -1)
                hc = torch.zeros(h_num, e_num, dtype=torch.int64, device=ids.device)
                hc.scatter_add_(1, ids_flat, torch.ones_like(ids_flat, dtype=torch.int64))
                hp = torch.zeros(h_num, e_num, dtype=torch.float32, device=ids.device)
                hp.scatter_add_(1, ids_flat, probs_flat)
                hc_cpu = hc.cpu()
                hp_cpu = hp.cpu()
                if li not in hits_by_layer:
                    hits_by_layer[li] = hc_cpu
                    probs_by_layer[li] = hp_cpu
                else:
                    hits_by_layer[li].add_(hc_cpu)
                    probs_by_layer[li].add_(hp_cpu)

                # Capture evenly spaced real tokens (video + audio + text) for pilot layers
                if li in pilot_layers:
                    p_idx = torch.linspace(0, s - 1, steps=min(toks_per_call, s), device=x.device).round().long()
                    pilot_x[li].append(heads.index_select(0, p_idx).to(device="cpu", dtype=torch.bfloat16))
                    pilot_ids[li].append(ids.index_select(1, p_idx).to(device="cpu", dtype=torch.int16))
                    pilot_probs[li].append(probs.index_select(1, p_idx).to(device="cpu", dtype=torch.float16))

        prev_li = active_layer[0]
        prev_dn = dn_rows_seen_this_call[0]
        active_layer[0] = li
        dn_rows_seen_this_call[0] = 0
        try:
            return orig_moe_mlp_fwd(self_moe, x)
        finally:
            active_layer[0] = prev_li
            dn_rows_seen_this_call[0] = prev_dn

    magi2_mod.Magi2Transformer.__init__ = _tagged_init
    magi2_mod.MultiHeadMoE.forward = _hooked_moe_mlp_fwd
    w4a8_ops._swiglu7_fast = _hooked_swiglu_fast
    magi2_mod.swiglu7 = _hooked_swiglu_ref

    swap = SwapConfig(
        vram_preset="Manual",
        vram_cache_gb=args.vram_cache_gb,
        ram_cache_gb=args.ram_cache_gb,
        experts_per_batch=128,
        token_chunk=1024,
    )
    bundle = {"model_path": args.unet, "code_dir": args.magi2_dir, "swap": swap}
    t0 = time.time()
    try:
        for pi, prompt in enumerate(CALIB_PROMPTS[: args.n_prompts]):
            print(f"[HESSIAN] Prompt {pi + 1}/{args.n_prompts}: {prompt[:72]}...", flush=True)
            cond = encode_text(args.qwen_w4a8, prompt, args.magi2_dir, tokenizer_override=str(tok_dir))
            sample_latents(
                model_bundle=bundle,
                cond=cond,
                width=args.width,
                height=args.height,
                seconds=args.seconds,
                fps=args.fps,
                steps=args.steps,
                top_k=8,
                seed=200 + pi,
                cache_mode="Off (Exact)",
                attention_backend="Flash H8",
            )
    finally:
        magi2_mod.Magi2Transformer.__init__ = orig_init
        magi2_mod.MultiHeadMoE.forward = orig_moe_mlp_fwd
        w4a8_ops._swiglu7_fast = orig_swiglu_fast
        magi2_mod.swiglu7 = orig_swiglu_ref

    if not h_gu_sum:
        raise RuntimeError("No MoE activations were captured — hook did not fire!")

    for li in sorted(h_gu_sum):
        tensors = {
            "H_gu": (h_gu_sum[li] / float(max(1, h_gu_cnt[li]))).contiguous(),
            "expert_hits": hits_by_layer[li].contiguous(),
            "expert_probs": probs_by_layer[li].contiguous(),
        }
        meta = {
            "layer": str(li),
            "tokens_gu": str(h_gu_cnt[li]),
            "tokens_dn": str(h_dn_cnt.get(li, 0)),
        }
        if li in h_dn_sum and h_dn_cnt.get(li, 0) > 0:
            tensors["H_dn"] = (h_dn_sum[li] / float(h_dn_cnt[li])).contiguous()
        save_file(tensors, str(args.out_dir / f"layer_{li:02d}.safetensors"), metadata=meta)

    for li in sorted(pilot_layers):
        if pilot_x.get(li):
            px = torch.cat(pilot_x[li], dim=0)[: args.max_pilot_tokens].contiguous()
            pid = torch.cat(pilot_ids[li], dim=1)[:, : args.max_pilot_tokens].contiguous()
            pp = torch.cat(pilot_probs[li], dim=1)[:, : args.max_pilot_tokens].contiguous()
            save_file(
                {"X_heads": px, "ids": pid, "probs": pp},
                str(args.out_dir / f"pilot_acts_layer_{li:02d}.safetensors"),
                metadata={"layer": str(li), "n_tokens": str(px.shape[0])},
            )
            print(f"[HESSIAN] Pilot acts layer {li:02d}: X_heads={tuple(px.shape)}, ids={tuple(pid.shape)}", flush=True)

    n_dn = len(h_dn_sum)
    sample_li = min(h_gu_sum)
    hit_pct = float((hits_by_layer[sample_li] > 0).float().mean().item() * 100.0)
    print(
        f"[HESSIAN] DONE: saved {len(h_gu_sum)} layers (H_dn captured: {n_dn}/{len(h_gu_sum)}, "
        f"layer {sample_li} tokens_gu={h_gu_cnt[sample_li]} tokens_dn={h_dn_cnt.get(sample_li, 0)} "
        f"expert_hit_rate={hit_pct:.1f}%) -> {args.out_dir} in {(time.time() - t0) / 60:.1f} min",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
