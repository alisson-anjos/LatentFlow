#!/usr/bin/env python3
"""Decode MAGI-2 Reflow latent pairs from Hugging Face into playable MP4s + metadata.jsonl.

Reads ``pairs/pair_XXXX.safetensors`` from ``Alissonerdx/MAGI-2-Reflow-Latents``, decodes
the clean denoised latents (``x0_video``, ``x0_audio`` — NOT ``x1_*`` initial noise) with
``TurboVAED`` + ``EAR_VAE`` (~3.5 GiB VRAM), encodes stereo MP4s via ``ffmpeg``, and uploads
``videos/pair_XXXX.mp4`` plus ``metadata.jsonl`` (for HF Dataset Viewer) with backoff retry.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors import safe_open


def _parse_pair_idx(path_in_repo: str, prefix: str, suffix: str) -> int | None:
    if not (path_in_repo.startswith(prefix) and path_in_repo.endswith(suffix)):
        return None
    try:
        return int(path_in_repo.removeprefix(prefix).removesuffix(suffix))
    except ValueError:
        return None


def _save_mp4(frames_u8: np.ndarray, waveform_f32: np.ndarray, sample_rate: int, fps: float, out_path: Path) -> None:
    h, w = int(frames_u8.shape[1]), int(frames_u8.shape[2])
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)
    try:
        # waveform_f32: [2, S] -> [S, 2]
        sf.write(str(wav_path), waveform_f32.T.astype(np.float32), sample_rate, subtype="FLOAT")
        tmp_mp4 = out_path.with_suffix(".mp4.tmp")
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
            "-i", str(wav_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-f", "mp4", "-movflags", "+faststart", str(tmp_mp4),
        ]
        subprocess.run(cmd, input=frames_u8.tobytes(), check=True)
        tmp_mp4.replace(out_path)
    finally:
        wav_path.unlink(missing_ok=True)


def _write_metadata_jsonl(meta_path: Path, meta_by_idx: dict[int, dict]) -> None:
    tmp = meta_path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for idx in sorted(meta_by_idx):
            f.write(json.dumps(meta_by_idx[idx], ensure_ascii=False) + "\n")
    tmp.replace(meta_path)


def _commit_with_retry(api, repo_id: str, video_paths: list[Path], meta_path: Path) -> None:
    from huggingface_hub import CommitOperationAdd

    if not video_paths:
        return
    ops = [
        CommitOperationAdd(path_in_repo=f"videos/{p.name}", path_or_fileobj=str(p))
        for p in video_paths
        if p.is_file()
    ]
    if meta_path.is_file():
        ops.append(CommitOperationAdd(path_in_repo="metadata.jsonl", path_or_fileobj=str(meta_path)))
    if not ops:
        return

    names = [p.stem for p in video_paths]
    msg = f"Add {len(video_paths)} decoded Reflow videos ({names[0]}..{names[-1]}) + metadata.jsonl"
    delays = [2.0, 5.0, 10.0, 20.0]
    for attempt in range(len(delays) + 1):
        try:
            api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=ops,
                commit_message=msg,
            )
            print(
                f"[DECODE-REFLOW] Uploaded {len(video_paths)} videos ({names[0]}..{names[-1]}) + metadata.jsonl -> {repo_id}",
                flush=True,
            )
            return
        except Exception as exc:
            if attempt >= len(delays):
                print(
                    f"[DECODE-REFLOW] ERROR uploading {names[0]}..{names[-1]} after {attempt + 1} tries: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                return
            wait_s = delays[attempt] + random.uniform(0.0, 2.5)
            print(f"[DECODE-REFLOW] Retry {attempt + 1}/{len(delays)} in {wait_s:.1f}s ({type(exc).__name__})", flush=True)
            time.sleep(wait_s)


def main() -> int:
    ap = argparse.ArgumentParser(description="Decode MAGI-2 Reflow latent pairs on HF into MP4s + metadata.jsonl.")
    ap.add_argument("--repo", type=str, default="Alissonerdx/MAGI-2-Reflow-Latents")
    ap.add_argument("--work-dir", type=Path, default=Path("/app/workspace/reflow_decode_cache"))
    ap.add_argument("--node-dir", type=Path, default=Path("/app/workspace/ComfyUI-MAGI2-W4A8"))
    ap.add_argument("--magi2-dir", type=Path, default=Path("/app/workspace/MAGI-2"))
    ap.add_argument("--turbo-vae", type=Path, default=Path("/app/workspace/MAGI-2/ckpt/turbo_vae"))
    ap.add_argument("--ear-vae", type=Path, default=Path("/app/workspace/MAGI-2/ckpt/ear_vae"))
    ap.add_argument("--audio-stats", type=Path, default=Path("/app/workspace/MAGI-2/ckpt/base/audio_latent_stats.safetensors"))
    ap.add_argument("--hf-token-file", type=Path, default=Path("/app/workspace/.hf_token"))
    ap.add_argument("--upload-every", type=int, default=8)
    ap.add_argument("--watch", action="store_true", help="Continuously poll HF for new pairs.")
    ap.add_argument("--poll-seconds", type=int, default=120)
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    work_dir = args.work_dir.expanduser().resolve()
    vid_dir = work_dir / "videos"
    tmp_dir = work_dir / "tmp_pairs"
    vid_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    meta_path = work_dir / "metadata.jsonl"

    tok = args.hf_token_file.read_text(encoding="utf-8").strip() if args.hf_token_file.is_file() else None
    api = HfApi(token=tok or None)

    # Load existing metadata.jsonl from HF so entries accumulate cleanly across runs
    meta_by_idx: dict[int, dict] = {}
    try:
        local_meta = hf_hub_download(
            repo_id=args.repo,
            filename="metadata.jsonl",
            repo_type="dataset",
            local_dir=str(work_dir),
            token=tok or None,
        )
        with open(local_meta, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "index" in rec:
                    meta_by_idx[int(rec["index"])] = rec
        print(f"[DECODE-REFLOW] Loaded {len(meta_by_idx)} existing rows from metadata.jsonl", flush=True)
    except Exception:
        pass

    sys.path.insert(0, str(args.node_dir.expanduser().resolve()))
    from backend.pipeline import ensure_magi2_imports  # type: ignore

    ensure_magi2_imports(args.magi2_dir)
    from inference.model.ear_vae import AudioVAE  # type: ignore
    from inference.model.turbo_vaed import get_turbo_vaed  # type: ignore
    from inference.pipeline.pipeline import tail_frames  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DECODE-REFLOW] Loading TurboVAED + EAR_VAE ONCE on {device} ...", flush=True)
    turbo = get_turbo_vaed(str(args.turbo_vae), device, torch.bfloat16)
    audio_vae = AudioVAE(str(args.ear_vae), str(args.audio_stats), device=device)
    sr = int(audio_vae.sample_rate)

    try:
        while True:
            repo_files = api.list_repo_files(repo_id=args.repo, repo_type="dataset")
            pair_map: dict[int, str] = {}
            done_vids: set[int] = set()
            for rf in repo_files:
                pi = _parse_pair_idx(rf, "pairs/pair_", ".safetensors")
                if pi is not None:
                    pair_map[pi] = rf
                    continue
                vi = _parse_pair_idx(rf, "videos/pair_", ".mp4")
                if vi is not None:
                    done_vids.add(vi)

            pending = sorted(idx for idx in pair_map if idx not in done_vids)
            print(
                f"[DECODE-REFLOW] Remote pairs={len(pair_map)} | decoded={len(done_vids)} | pending={len(pending)}",
                flush=True,
            )

            upload_buf: list[Path] = []
            for idx in pending:
                t0 = time.time()
                rf = pair_map[idx]
                local_pair = Path(
                    hf_hub_download(
                        repo_id=args.repo,
                        filename=rf,
                        repo_type="dataset",
                        local_dir=str(tmp_dir),
                        token=tok or None,
                    )
                )
                try:
                    with safe_open(str(local_pair), framework="pt", device="cpu") as f:
                        meta = f.metadata() or {}
                        # Decode CLEAN denoised latents (x0_*), NOT initial Gaussian noise (x1_*)
                        x0_vid = f.get_tensor("x0_video")
                        x0_aud = f.get_tensor("x0_audio")

                    fps = float(meta.get("fps", "12.5"))
                    with torch.no_grad():
                        vid = turbo.decode(x0_vid[None].to(device, torch.bfloat16))[0]
                        frames = vid.float().mul(0.5).add(0.5).clamp(0.0, 1.0).mul(255.0).round()
                        frames_t = frames.permute(1, 2, 3, 0).to(torch.uint8).cpu()
                        tail = tail_frames(fps)
                        if tail > 0:
                            frames_t = torch.cat([frames_t, frames_t[-1:].repeat(tail, 1, 1, 1)], dim=0)
                        frames_u8 = frames_t.numpy()
                        del vid, frames, frames_t

                        wav = audio_vae.decode(x0_aud.to(device)).float().cpu()
                        target_samples = round(frames_u8.shape[0] * sr / fps)
                        wav_np = wav[..., :target_samples].contiguous().numpy()
                        del wav

                    out_mp4 = vid_dir / f"pair_{idx:04d}.mp4"
                    _save_mp4(frames_u8, wav_np, sr, fps, out_mp4)

                    meta_by_idx[idx] = {
                        "file_name": f"videos/pair_{idx:04d}.mp4",
                        "pair_file": rf,
                        "index": int(meta.get("index", idx)),
                        "seed": int(meta.get("seed", 0)),
                        "prompt": str(meta.get("prompt", "")),
                        "width": int(meta.get("width", frames_u8.shape[2])),
                        "height": int(meta.get("height", frames_u8.shape[1])),
                        "fps": fps,
                        "seconds": float(meta.get("seconds", round(frames_u8.shape[0] / fps, 2))),
                        "steps": int(meta.get("steps", 16)),
                    }
                    upload_buf.append(out_mp4)
                    print(
                        f"[DECODE-REFLOW] Decoded pair_{idx:04d}.mp4 ({frames_u8.shape[0]}f @ {fps:g}fps) in {time.time() - t0:.2f}s",
                        flush=True,
                    )
                finally:
                    local_pair.unlink(missing_ok=True)

                if len(upload_buf) >= max(1, int(args.upload_every)):
                    _write_metadata_jsonl(meta_path, meta_by_idx)
                    _commit_with_retry(api, args.repo, upload_buf, meta_path)
                    upload_buf.clear()

            if upload_buf:
                _write_metadata_jsonl(meta_path, meta_by_idx)
                _commit_with_retry(api, args.repo, upload_buf, meta_path)
                upload_buf.clear()

            if not args.watch:
                break
            time.sleep(max(10, int(args.poll_seconds)))
    finally:
        del turbo, audio_vae
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
