#!/usr/bin/env python3
"""Build the F1 4-step distillation dataset for MAGI-2 (482B) in LatentFlow.

Produces both artifacts required by ``templates/60_magi2_f1_phased_dmd2_4step.json``:
1. ``--mode prompts``:
   Downloads & curates a balanced prompt catalog (default 4,000 prompts across fast motion,
   human dialogue/speech, close-up faces/textures, camera moves, and night/stylized scenes)
   from ``zjwfufu/SMD-H3-T2VA-100K`` + curated 3-part MAGI-2 prompts, encodes them with
   ``Qwen3.5-27B`` W4A8, and packs them into ``text_embeddings.tar``.
2. ``--mode trajectories``:
   Runs exact 16-step Teacher inference (``entropack_perexpert_3.4b`` or ``w4a8``) across
   multi-resolution clips (``640x352`` & ``896x512``, ``3.3s @ 12.5fps``), saving coupled
   ``x0_video``, ``x0_audio``, ``x1_video``, ``x1_audio``, ``text``, AND exact intermediate
   ODE knots (``knots_video``, ``knots_audio``, ``knots_t`` at ``[1.0, 0.9545, 0.875, 0.70, 0.0]``)
   for Stage 1 ODE Warm-Start, I2V conditioning, and Stage 2 Video-Only Critic GAN.

Usage (on RTX PRO 6000 / H100 NVL / H200 / B200 pod):
    python scripts/build_magi2_f1_dataset.py --mode prompts --count 4000 --out ./workspace/datasets/f1_prompts
    python scripts/build_magi2_f1_dataset.py --mode trajectories --count 500 --prompts-tar ./workspace/datasets/f1_prompts/text_embeddings.tar --out ./workspace/datasets/magi2_teacher_pairs --model ./workspace/models/MAGI-2/entropack_perexpert_3.4b_sharded
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

# Curated category keywords used to balance prompts from SMD-H3-T2VA-100K
CATEGORIES: dict[str, tuple[str, ...]] = {
    "action_motion": ("run", "sprint", "jump", "dance", "fight", "surf", "skate", "gallop", "splash", "fly", "dive", "race", "spin", "wind", "storm"),
    "dialogue_speech": ('"', "says:", "speaks", "whisper", "laugh", "sing", "conversation", "interview", "voice", "talking", "dialogue"),
    "closeup_detail": ("close-up", "closeup", "portrait", "face", "eyes", "hands", "skin", "feathers", "fur", "fabric", "macro", "raindrops"),
    "camera_motion": ("tracking", "dolly", "pan", "orbit", "crane", "drone", "aerial", "handheld", "zoom", "push in", "steadicam"),
    "night_stylized": ("neon", "night", "cyberpunk", "anime", "3d", "oil painting", "cinematic", "sunset", "candle", "fire", "aurora", "rain"),
}

TARGET_MIX = {
    "action_motion": 0.25,
    "dialogue_speech": 0.25,
    "closeup_detail": 0.20,
    "camera_motion": 0.15,
    "night_stylized": 0.15,
}


def _classify(prompt: str) -> str:
    low = prompt.lower()
    for cat, kws in CATEGORIES.items():
        if any(kw in low for kw in kws):
            return cat
    return "general"


def _fetch_smd_prompts(max_scan: int = 30000, seed: int = 42) -> list[str]:
    """Stream prompts from zjwfufu/SMD-H3-T2VA-100K via huggingface_hub."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = [
        f for f in api.list_repo_files("zjwfufu/SMD-H3-T2VA-100K", repo_type="dataset")
        if f.endswith("records.jsonl")
    ]
    rng = random.Random(seed)
    rng.shuffle(files)
    prompts: list[str] = []
    seen: set[str] = set()
    for rel in files:
        local = hf_hub_download("zjwfufu/SMD-H3-T2VA-100K", rel, repo_type="dataset")
        with open(local, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                txt = (row.get("prompt") or row.get("caption") or row.get("text") or "").strip()
                if len(txt) < 40 or txt in seen:
                    continue
                seen.add(txt)
                prompts.append(txt)
                if len(prompts) >= max_scan:
                    return prompts
    return prompts


def _balance_prompts(pool: list[str], count: int, seed: int = 42) -> list[dict[str, str]]:
    rng = random.Random(seed)
    buckets: dict[str, list[str]] = {k: [] for k in (*CATEGORIES, "general")}
    for p in pool:
        buckets[_classify(p)].append(p)
    for b in buckets.values():
        rng.shuffle(b)

    selected: list[dict[str, str]] = []
    used: set[str] = set()
    for cat, frac in TARGET_MIX.items():
        want = int(round(count * frac))
        for p in buckets[cat][:want]:
            if p not in used:
                used.add(p)
                selected.append({"category": cat, "prompt": p})
    # Fill any remainder across all buckets
    rest = [p for b in buckets.values() for p in b if p not in used]
    rng.shuffle(rest)
    for p in rest[: max(0, count - len(selected))]:
        selected.append({"category": _classify(p), "prompt": p})
    rng.shuffle(selected)
    return selected[:count]


def build_prompts(args: argparse.Namespace) -> None:
    from latentflow.models.magi2.text_encoder import Magi2TextEncoder, text_encoder_path

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_dir = out_dir / "pairs"
    emb_dir.mkdir(exist_ok=True)

    if args.prompts_file:
        raw_lines = [l.strip() for l in Path(args.prompts_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        catalog = [{"category": _classify(p), "prompt": p} for p in raw_lines[: args.count]]
    else:
        print(f"[F1-Dataset] Streaming candidate prompts from zjwfufu/SMD-H3-T2VA-100K...", flush=True)
        pool = _fetch_smd_prompts(max_scan=max(args.count * 6, 12000), seed=args.seed)
        catalog = _balance_prompts(pool, args.count, seed=args.seed)

    (out_dir / "prompts.jsonl").write_text(
        "\n".join(json.dumps({"index": i, **row}, ensure_ascii=False) for i, row in enumerate(catalog)) + "\n",
        encoding="utf-8",
    )
    print(f"[F1-Dataset] Curated {len(catalog)} balanced prompts -> {out_dir / 'prompts.jsonl'}", flush=True)

    # Encode only missing indices so runs are resumable
    todo_idx = [i for i in range(len(catalog)) if not (emb_dir / f"pair_{i:05d}.safetensors").is_file()]
    if todo_idx:
        te_path = Path(args.text_encoder) if args.text_encoder else text_encoder_path({})
        enc = Magi2TextEncoder(te_path, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        try:
            texts = [catalog[i]["prompt"] for i in todo_idx]
            t0 = time.perf_counter()
            embeds = enc.encode(
                texts,
                progress=lambda done, tot: print(f"  [Encode Layer] {done}/{tot} ({time.perf_counter()-t0:.0f}s)", flush=True)
                if (done % 5 == 0 or done == 1 or done == tot) else None,
            )
            for idx, emb in zip(todo_idx, embeds):
                save_file(
                    {"text": emb.to(torch.bfloat16).contiguous().cpu()},
                    str(emb_dir / f"pair_{idx:05d}.safetensors"),
                    metadata={"prompt": catalog[idx]["prompt"], "category": catalog[idx]["category"]},
                )
        finally:
            enc.close()

    tar_path = out_dir / "text_embeddings.tar"
    with tarfile.open(tar_path, "w") as tar:
        for f in sorted(emb_dir.glob("*.safetensors")):
            tar.add(f, arcname=f.name)
    print(f"[F1-Dataset] Packed {len(list(emb_dir.glob('*.safetensors')))} embeddings -> {tar_path}", flush=True)


def _shift(t: float, s: float) -> float:
    return (s * t) / (1.0 + (s - 1.0) * t)


def build_trajectories(args: argparse.Namespace) -> None:
    """Generate 16-step MAGI-2 Teacher trajectories with exact 4-step ODE knots for Stage 1 Warm-Start + Video GAN."""
    from latentflow.models.magi2 import Magi2Config, Magi2Transformer
    from latentflow.models.magi2.sequence import latent_lengths
    from latentflow.models.magi2.weights import open_weights
    from latentflow.training.dmd2.inputs import read_embeddings

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = read_embeddings({"path": str(args.prompts_tar), "limit": args.count}, lambda p: Path(p))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = Magi2Config()
    weights = open_weights(Path(args.model), cfg, device, ram_cache_gb=args.ram_cache_gb, vram_cache_gb=args.vram_cache_gb)
    with torch.device("meta"):
        model = Magi2Transformer(cfg)
    model.attach(weights, device)

    # 16-step Teacher schedule -> capture knots every 4 steps (exact 4-step targets: u = 1.0, 0.75, 0.50, 0.25, 0.0)
    teacher_steps = int(args.teacher_steps)
    knot_stride = max(1, teacher_steps // 4)
    u_grid = [1.0 - i / float(teacher_steps) for i in range(teacher_steps + 1)]
    tv_grid = [_shift(u, cfg.video_shift) for u in u_grid]
    ta_grid = [_shift(u, cfg.audio_shift) for u in u_grid]

    resolutions = [(640, 352), (896, 512)]
    rng = random.Random(args.seed)

    try:
        for idx, p in enumerate(prompts):
            out_file = out_dir / f"pair_{idx:05d}.safetensors"
            if out_file.is_file():
                continue
            w, h = resolutions[idx % len(resolutions)]
            fps = 12.5
            seconds = float(args.seconds)
            t_lat, a_rows = latent_lengths(cfg, seconds, fps)
            gen = torch.Generator(device=device).manual_seed(args.seed + idx)
            x1_v = torch.randn((cfg.video_channels, t_lat, h // 16, w // 16), generator=gen, device=device, dtype=torch.float32)
            x1_a = torch.randn((a_rows, cfg.audio_channels), generator=gen, device=device, dtype=torch.float32)
            xv, xa = x1_v.clone(), x1_a.clone()
            text = p.conditioning["embeds"].to(device)

            knots_v = [xv.to(torch.bfloat16).cpu()]
            knots_a = [xa.to(torch.bfloat16).cpu()]
            knots_t = [float(tv_grid[0])]

            t0 = time.perf_counter()
            with torch.inference_mode():
                for si in range(teacher_steps):
                    vv, va = model(xv, xa, text, tv_grid[si], ta_grid[si], fps)
                    xv = xv + (tv_grid[si + 1] - tv_grid[si]) * vv.float()
                    xa = xa + (ta_grid[si + 1] - ta_grid[si]) * va.float()
                    if (si + 1) % knot_stride == 0 or si + 1 == teacher_steps:
                        knots_v.append(xv.to(torch.bfloat16).cpu())
                        knots_a.append(xa.to(torch.bfloat16).cpu())
                        knots_t.append(float(tv_grid[si + 1]))

            save_file(
                {
                    "x1_video": x1_v.to(torch.bfloat16).cpu().contiguous(),
                    "x1_audio": x1_a.to(torch.bfloat16).cpu().contiguous(),
                    "x0_video": xv.to(torch.bfloat16).cpu().contiguous(),
                    "x0_audio": xa.to(torch.bfloat16).cpu().contiguous(),
                    "text": text.to(torch.bfloat16).cpu().contiguous(),
                    "knots_video": torch.stack(knots_v).contiguous(),
                    "knots_audio": torch.stack(knots_a).contiguous(),
                    "knots_t": torch.tensor(knots_t, dtype=torch.float32),
                },
                str(out_file),
                metadata={
                    "index": str(idx),
                    "seed": str(args.seed + idx),
                    "prompt": p.text,
                    "width": str(w),
                    "height": str(h),
                    "fps": str(fps),
                    "seconds": str(seconds),
                    "steps": str(teacher_steps),
                },
            )
            print(f"[Traj {idx + 1}/{len(prompts)}] {w}x{h} {seconds:g}s ({len(knots_t)} knots) in {time.perf_counter()-t0:.1f}s -> {out_file.name}", flush=True)
    finally:
        model.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build MAGI-2 F1 4-step distillation prompts & Teacher trajectories.")
    ap.add_argument("--mode", choices=["prompts", "trajectories"], required=True)
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--count", type=int, default=4000, help="Number of prompts or trajectories")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompts-file", default="", help="Optional local .txt file of prompts instead of SMD-H3-T2VA-100K")
    ap.add_argument("--text-encoder", default="", help="Optional path to qwen3.5_27b_w4a8_int.safetensors")
    ap.add_argument("--prompts-tar", default="", help="Path to text_embeddings.tar or folder (for --mode trajectories)")
    ap.add_argument("--model", default="", help="Path to MAGI-2 Teacher checkpoint (e.g. entropack_perexpert_3.4b_sharded)")
    ap.add_argument("--teacher-steps", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=3.3)
    ap.add_argument("--ram-cache-gb", type=float, default=0.0)
    ap.add_argument("--vram-cache-gb", type=float, default=0.0)
    args = ap.parse_args()
    if args.mode == "prompts":
        build_prompts(args)
    else:
        build_trajectories(args)


if __name__ == "__main__":
    main()
