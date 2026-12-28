#!/usr/bin/env python3
"""Resumable MAGI-2 W4A8 Reflow teacher-pair generator (variable-length multi-prompt batching).

Generates coupled (x1_video, x1_audio, x0_video, x0_audio, text) latents from exact 16-step
MAGI-2 W4A8 denoising using audiovisual prompts from ``zjwfufu/SMD-H3-T2VA-100K`` (records.jsonl).
On high-RAM GPUs (e.g. 96 GB VRAM + 250 GB RAM), ALL 36 MoE layers stay resident in VRAM + RAM
for ZERO SSD reads after batch 0 step 1.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import save_file


def _load_smd_prompts(total_needed: int, cache_dir: Path) -> list[str]:
    from huggingface_hub import hf_hub_download

    prompts: list[str] = []
    part_idx = 0
    while len(prompts) < total_needed:
        part_name = f"parts/{part_idx:05d}/records.jsonl"
        local = hf_hub_download(
            repo_id="zjwfufu/SMD-H3-T2VA-100K",
            filename=part_name,
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
        with open(local, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                p = str(rec.get("prompt") or rec.get("text") or "").strip()
                if p:
                    prompts.append(p)
        part_idx += 1
        if part_idx > 20:
            break
    if len(prompts) < total_needed:
        raise RuntimeError(f"Only loaded {len(prompts)} prompts, needed {total_needed}")
    return prompts[:total_needed]


def _save_pair(
    out_path: Path,
    x1_vid: torch.Tensor,
    x1_aud: torch.Tensor,
    x0_vid: torch.Tensor,
    x0_aud: torch.Tensor,
    text_feat: torch.Tensor,
    meta: dict[str, str],
) -> None:
    tmp = out_path.with_suffix(".safetensors.tmp")
    save_file(
        {
            "x1_video": x1_vid.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "x1_audio": x1_aud.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "x0_video": x0_vid.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "x0_audio": x0_aud.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "text": text_feat.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
        },
        str(tmp),
        metadata=meta,
    )
    tmp.replace(out_path)


def _mem_line(device: torch.device) -> str:
    rss = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / (1024**2)
                    break
    except OSError:
        pass
    if device.type == "cuda":
        cur = torch.cuda.memory_allocated(device) / (1024**3)
        pk = torch.cuda.max_memory_allocated(device) / (1024**3)
        return f"VRAM={cur:.2f}/{pk:.2f} GiB | RAM={rss:.1f} GiB"
    return f"RAM={rss:.1f} GiB"


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate MAGI-2 W4A8 Reflow teacher pairs.")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=250)
    ap.add_argument("--out-dir", type=Path, default=Path("/app/workspace/reflow_pairs"))
    ap.add_argument("--node-dir", type=Path, default=Path("/app/workspace/ComfyUI-MAGI2-W4A8"))
    ap.add_argument("--unet", type=Path, default=Path("/app/workspace/models/magi2_w4a8_int.safetensors"))
    ap.add_argument("--qwen-w4a8", type=Path, default=Path("/app/workspace/models/qwen3.5_27b_w4a8_int.safetensors"))
    ap.add_argument("--tokenizer-dir", type=Path, default=Path("/app/workspace/models/text_encoder"))
    ap.add_argument("--magi2-dir", type=Path, default=Path("/app/workspace/MAGI-2"))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=352)
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--vram-cache-gb", type=float, default=78.0)
    ap.add_argument("--ram-cache-gb", type=float, default=185.0)
    ap.add_argument("--experts-per-batch", type=int, default=256)
    ap.add_argument("--token-chunk", type=int, default=1024)
    ap.add_argument("--base-seed", type=int, default=1000)
    ap.add_argument("--no-direct-io", action="store_true")
    ap.add_argument("--upload-repo", type=str, default="", help="Optional HF dataset repo to stream pairs to in real time.")
    ap.add_argument("--upload-every", type=int, default=8, help="Upload every N newly generated pairs.")
    ap.add_argument("--hf-token-file", type=Path, default=Path("/app/workspace/.hf_token"))
    args = ap.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    text_dir = out_dir / "text_cache"
    smd_dir = out_dir / "smd_prompts"
    out_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    smd_dir.mkdir(parents=True, exist_ok=True)

    # Wire MAGI-2-ComfyUI backend cleanly without modifying sys layout
    node_parent = str(args.node_dir.expanduser().resolve().parent)
    node_pkg_name = args.node_dir.expanduser().resolve().name
    if node_parent not in sys.path:
        sys.path.insert(0, node_parent)

    import importlib

    # Load backend modules via package path
    sys.path.insert(0, str(args.node_dir.expanduser().resolve()))
    from backend.pipeline import ensure_magi2_imports, free_memory  # type: ignore
    from backend.qwen_w4a8 import W4A8JointTextEncoder  # type: ignore
    from backend.w4a8_ops import StreamingMagi2Wrapper  # type: ignore

    ensure_magi2_imports(args.magi2_dir)
    from inference.common.magi2_config import load_config  # type: ignore
    from inference.model.magi2 import ForwardContext, Magi2Transformer, TEXT  # type: ignore
    from inference.pipeline.data_proxy import References, Sequence, sinusoidal_embedding_1d, tokens  # type: ignore
    from inference.pipeline.pipeline import _shift, latent_lengths, sample_noise  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    indices = list(range(args.start, args.start + args.count))

    # Optional real-time HF dataset uploader (single background worker with conflict retry)
    hf_api = None
    remote_done: set[int] = set()
    upload_pool: ThreadPoolExecutor | None = None
    upload_queue: list[Path] = []
    upload_futs: list[Future] = []
    if args.upload_repo.strip():
        from huggingface_hub import CommitOperationAdd, HfApi

        tok = None
        if args.hf_token_file.is_file():
            tok = args.hf_token_file.read_text(encoding="utf-8").strip() or None
        hf_api = HfApi(token=tok)
        try:
            for rf in hf_api.list_repo_files(repo_id=args.upload_repo, repo_type="dataset"):
                if rf.startswith("pairs/pair_") and rf.endswith(".safetensors"):
                    try:
                        remote_done.add(int(rf.removeprefix("pairs/pair_").removesuffix(".safetensors")))
                    except ValueError:
                        pass
        except Exception as exc:
            print(f"[HF-UPLOAD] Warning: could not list remote files ({type(exc).__name__}); using local state only.", flush=True)
        upload_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hf_upload")

    def _upload_batch(files: list[Path]) -> None:
        if not files or hf_api is None:
            return
        from huggingface_hub import CommitOperationAdd

        ops = [
            CommitOperationAdd(path_in_repo=f"pairs/{p.name}", path_or_fileobj=str(p))
            for p in files
            if p.is_file()
        ]
        if not ops:
            return
        names = [p.stem for p in files]
        msg = f"Add {len(ops)} MAGI-2 Reflow pairs ({names[0]}..{names[-1]})"
        delays = [2.0, 5.0, 10.0, 20.0]
        for attempt in range(len(delays) + 1):
            try:
                hf_api.create_commit(
                    repo_id=args.upload_repo,
                    repo_type="dataset",
                    operations=ops,
                    commit_message=msg,
                )
                print(
                    f"[HF-UPLOAD] Uploaded {len(ops)} pairs ({names[0]}..{names[-1]}) -> {args.upload_repo}",
                    flush=True,
                )
                return
            except Exception as exc:
                if attempt >= len(delays):
                    print(
                        f"[HF-UPLOAD] ERROR uploading {names[0]}..{names[-1]} after {attempt + 1} tries: {type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    return
                wait_s = delays[attempt] + random.uniform(0.0, 2.5)
                print(
                    f"[HF-UPLOAD] Retry {attempt + 1}/{len(delays)} in {wait_s:.1f}s ({type(exc).__name__})",
                    flush=True,
                )
                time.sleep(wait_s)

    def _flush_uploads(force: bool = False) -> None:
        nonlocal upload_queue
        if upload_pool is None:
            return
        if force or len(upload_queue) >= max(1, int(args.upload_every)):
            chunk = list(upload_queue)
            upload_queue = []
            if chunk:
                upload_futs.append(upload_pool.submit(_upload_batch, chunk))

    pending = [
        idx
        for idx in indices
        if not (out_dir / f"pair_{idx:04d}.safetensors").is_file() and idx not in remote_done
    ]
    print(
        f"[REFLOW-GEN] Range [{args.start}, {args.start + args.count}) | "
        f"done={len(indices) - len(pending)}/{len(indices)} (remote={len([i for i in indices if i in remote_done])}) | "
        f"pending={len(pending)} | {args.width}x{args.height} @ {args.fps:g} fps, {args.seconds:g}s, "
        f"steps={args.steps}, batch={args.batch_size} | upload={args.upload_repo or 'off'}",
        flush=True,
    )
    if not pending:
        print("[REFLOW-GEN] All requested pairs already exist!", flush=True)
        if upload_pool is not None:
            upload_pool.shutdown(wait=True)
        return 0

    all_prompts = _load_smd_prompts(args.start + args.count, smd_dir)

    # Phase 1: Encode missing text prompts ONCE with 0.90 GiB VRAM W4A8 Qwen3.5-27B
    need_text = [idx for idx in pending if not (text_dir / f"text_{idx:04d}.pt").is_file()]
    if need_text:
        print(f"[REFLOW-GEN] Phase 1: encoding {len(need_text)} prompts with W4A8 Qwen3.5-27B ...", flush=True)
        t_enc = time.time()
        free_memory(device, unload_models=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        enc = W4A8JointTextEncoder(
            qwen_w4a8_path=args.qwen_w4a8,
            tokenizer_dir=args.tokenizer_dir,
            device=device,
            stream_layers=True,
        )
        try:
            for k, idx in enumerate(need_text, 1):
                feat = enc.encode(all_prompts[idx], []).detach().cpu().to(torch.bfloat16)
                tmp = text_dir / f"text_{idx:04d}.pt.tmp"
                torch.save(feat, tmp)
                tmp.replace(text_dir / f"text_{idx:04d}.pt")
                if k % 25 == 0 or k == len(need_text):
                    print(
                        f"[REFLOW-GEN]   Encoded {k}/{len(need_text)} ({time.time() - t_enc:.1f}s) | {_mem_line(device)}",
                        flush=True,
                    )
        finally:
            enc.close()
            del enc
            free_memory(device, unload_models=False)

    # Phase 2: Load MAGI-2 ONCE and keep ALL layers resident in VRAM + RAM
    print(
        f"[REFLOW-GEN] Phase 2: loading MAGI-2 W4A8 ONCE "
        f"(vram_cache={args.vram_cache_gb:g}G, ram_cache={args.ram_cache_gb:g}G, epb={args.experts_per_batch}) ...",
        flush=True,
    )
    cfg = load_config(str(args.magi2_dir / "configs" / "magi2.json"))
    ec = cfg.evaluation_config
    T, A = latent_lengths(float(args.seconds), float(args.fps), ec.vae_stride[0])
    grid = (T, args.height // ec.vae_stride[1], args.width // ec.vae_stride[2])
    schedule = torch.linspace(1.0, 0.0, int(args.steps) + 1, dtype=torch.float32)
    video_ts, audio_ts = _shift(schedule, ec.shift), _shift(schedule, ec.audio_shift)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.device("meta"):
        model = Magi2Transformer(cfg.arch_config)
    model.reset_buffers()

    wrapper = StreamingMagi2Wrapper(
        model,
        args.unet,
        device=device,
        ram_cache_gb=float(args.ram_cache_gb),
        vram_cache_gb=float(args.vram_cache_gb),
        top_k_override=int(args.top_k),
        experts_per_batch=int(args.experts_per_batch),
        token_chunk=int(args.token_chunk),
        prefetch=True,
        fast_grouped_mm=True,
        direct_io=not args.no_direct_io,
        cache_mode="Off (Exact)",
        total_steps=int(args.steps),
        batch_size=int(args.batch_size),
    )

    t_all = time.time()
    generated = 0
    bs = max(1, int(args.batch_size))
    pin_ok = device.type == "cuda"
    t_grid, h_grid, w_grid = grid

    try:
        for b_start in range(0, len(pending), bs):
            batch_ids = pending[b_start : b_start + bs]
            B = len(batch_ids)
            t_batch = time.time()

            text_feats = [torch.load(text_dir / f"text_{idx:04d}.pt", map_location="cpu", weights_only=True) for idx in batch_ids]
            seqs = [
                Sequence(
                    ec.data_proxy_config,
                    grid=grid,
                    fps=float(args.fps),
                    stride=ec.vae_stride[0],
                    audio_len=A,
                    text=tf.to(device),
                    refs=References(audios=[], images=[], videos=[], audio_parents=[]),
                    device=device,
                )
                for tf in text_feats
            ]
            ropes = [model.pre_adapter.rope(s.coords) for s in seqs]
            ctxs = [ForwardContext(s.modality, s.valid) for s in seqs]
            trows = [s.text[: int((s.modality == TEXT).sum())] for s in seqs]

            seeds = [int(args.base_seed) + idx for idx in batch_ids]
            x1_videos = [
                sample_noise((1, ec.z_dim, *grid), seed=sd, stream="base_video", device=device)[0]
                for sd in seeds
            ]
            x1_audios = [
                sample_noise((1, A, 64), seed=sd, stream="base_audio", device=device)[0]
                for sd in seeds
            ]
            videos = [v.clone() for v in x1_videos]
            audios = [a.clone() for a in x1_audios]

            for step_i in range(int(args.steps)):
                t_step = time.time()
                video_t = video_ts[step_i].repeat(T).float().to(device)
                hiddens_cpu: list[torch.Tensor] = []
                for b in range(B):
                    seq_b = seqs[b]
                    raw_t = torch.zeros(seq_b.total, device=device)
                    raw_t[: seq_b.V] = video_t.repeat_interleave(seq_b.V // video_t.numel())
                    if seq_b.A:
                        raw_t[seq_b.V : seq_b.V + seq_b.A] = float(audio_ts[step_i])
                    time_features = sinusoidal_embedding_1d(ec.data_proxy_config.time_channel_dim, raw_t)
                    time_features[seq_b.valid :] = 0
                    x_b = seq_b.static_x.clone()
                    x_b[: seq_b.V, : videos[b].shape[0]] = tokens(videos[b]).float()
                    if seq_b.A:
                        x_b[seq_b.V : seq_b.V + seq_b.A, : audios[b].shape[1]] = audios[b].float()
                    hid_b = model.pre_adapter(x_b, trows[b], seq_b.modality)
                    hid_b[:, : time_features.shape[-1]] = time_features.to(hid_b.dtype)
                    hp = hid_b[ctxs[b].perm]
                    hb_cpu = torch.empty(hp.shape, dtype=hp.dtype, device="cpu", pin_memory=pin_ok)
                    hb_cpu.copy_(hp, non_blocking=pin_ok)
                    hiddens_cpu.append(hb_cpu)
                    del x_b, hid_b, hp, time_features, raw_t
                if pin_ok:
                    torch.cuda.current_stream(device).synchronize()

                hiddens_cpu = wrapper.run_batched_step(hiddens_cpu, ropes, ctxs)

                dv = (video_ts[step_i] - video_ts[step_i + 1]).to(device)
                da = (audio_ts[step_i] - audio_ts[step_i + 1]).to(device)
                for b in range(B):
                    seq_b = seqs[b]
                    hid_b = hiddens_cpu[b].to(device)[ctxs[b].inv_perm]
                    out_b = model.post_adapter(hid_b, seq_b.modality)
                    v_vel = out_b[: seq_b.V, : videos[b].shape[0]].reshape(t_grid, h_grid, w_grid, -1).permute(3, 0, 1, 2)
                    a_vel = out_b[seq_b.V : seq_b.V + seq_b.A]
                    videos[b] = videos[b] - v_vel * dv
                    audios[b] = audios[b] - a_vel * da
                    del hid_b, out_b, v_vel, a_vel
                del hiddens_cpu

                if step_i == 0 or (step_i + 1) % 4 == 0 or step_i + 1 == args.steps:
                    dt_s = time.time() - t_step
                    print(
                        f"[REFLOW-GEN]   batch {b_start // bs + 1} step {step_i + 1:02d}/{args.steps:02d} "
                        f"({dt_s:.1f}s, {dt_s / B:.1f}s/clip) | cached={len(wrapper._layer_moe_vram)}V/{len(wrapper._layer_moe_ram)}R | {_mem_line(device)}",
                        flush=True,
                    )

            # Save each pair immediately (resumable!)
            for b, idx in enumerate(batch_ids):
                out_path = out_dir / f"pair_{idx:04d}.safetensors"
                _save_pair(
                    out_path,
                    x1_videos[b],
                    x1_audios[b],
                    videos[b],
                    audios[b],
                    text_feats[b],
                    {
                        "index": str(idx),
                        "seed": str(seeds[b]),
                        "prompt": all_prompts[idx][:2000],
                        "width": str(args.width),
                        "height": str(args.height),
                        "fps": str(args.fps),
                        "seconds": str(args.seconds),
                        "steps": str(args.steps),
                    },
                )
                upload_queue.append(out_path)
            _flush_uploads(force=False)
            generated += B
            dt_b = time.time() - t_batch
            avg_per_clip = (time.time() - t_all) / generated
            rem = len(pending) - generated
            eta_min = (rem * avg_per_clip) / 60.0
            print(
                f"[REFLOW-GEN] Saved batch {batch_ids[0]}..{batch_ids[-1]} in {dt_b / 60:.1f} min "
                f"({dt_b / B:.1f}s/clip) | progress={generated}/{len(pending)} | ETA={eta_min:.1f} min | {_mem_line(device)}",
                flush=True,
            )
            del seqs, ropes, ctxs, trows, x1_videos, x1_audios, videos, audios, text_feats
            gc.collect()
    finally:
        _flush_uploads(force=True)
        if upload_pool is not None:
            for fut in upload_futs:
                try:
                    fut.result()
                except Exception as exc:
                    print(f"[HF-UPLOAD] Background upload error: {exc}", flush=True)
            upload_pool.shutdown(wait=True)
        wrapper.close()
        del model, wrapper
        free_memory(device, unload_models=False)

    print(f"[REFLOW-GEN] DONE! Generated {generated} pairs in {(time.time() - t_all) / 60:.1f} min -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
