#!/usr/bin/env python3
"""Streaming shard-by-shard Hugging Face model quantization using LatentFlow's engine.

Downloads one shard at a time, quantizes it with LatentFlow, deletes the raw shard and cache blobs,
optionally joins all converted shards into a single .safetensors file (O(1) RAM, deleting parts as
it copies), verifies the result, and optionally uploads it to Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download

from latentflow.engine.model_tools.quantize import DEFAULT_SKIP, convert_file
from latentflow.engine.model_tools.single_file import _header, join_shards

_DTYPE_MAP: dict[str, tuple[torch.dtype, int]] = {
    "F32": (torch.float32, 4),
    "F16": (torch.float16, 2),
    "BF16": (torch.bfloat16, 2),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "F8_E4M3": (torch.float8_e4m3fn, 1),
    "I16": (torch.int16, 2),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
}


def _pread_tensor(fd: int, data_start: int, info: dict, index0: int | None = None) -> torch.Tensor:
    """Read a tensor (or its slice ``[index0]`` along dim 0) using ``os.pread`` — works on files larger than RAM."""
    dtype_str = info["dtype"]
    if dtype_str not in _DTYPE_MAP:
        raise RuntimeError(f"Unsupported safetensors dtype for pread: {dtype_str}")
    dtype, elem_size = _DTYPE_MAP[dtype_str]
    shape = list(info["shape"])
    begin, end = info["data_offsets"]
    if index0 is None:
        nbytes = end - begin
        offset = data_start + begin
        out_shape = shape
    else:
        row_elems = math.prod(shape[1:]) if len(shape) > 1 else 1
        nbytes = row_elems * elem_size
        offset = data_start + begin + index0 * nbytes
        out_shape = shape[1:]
    chunks: list[bytes] = []
    remaining = nbytes
    pos = offset
    while remaining > 0:
        data = os.pread(fd, min(remaining, 64 << 20), pos)
        if not data:
            raise RuntimeError(f"Unexpected EOF reading {nbytes} bytes at offset {offset}")
        chunks.append(data)
        pos += len(data)
        remaining -= len(data)
    raw = b"".join(chunks) if len(chunks) > 1 else chunks[0]
    return torch.frombuffer(bytearray(raw), dtype=dtype).reshape(out_shape)

INDEX_FILE = "model.safetensors.index.json"
DEFAULT_META_FILES = ("audio_latent_stats.safetensors", "LICENSE", "NOTICE", "README.md")


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] {msg}", flush=True)


def _disk_free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024**3)


def _cleanup_download(raw_dir: Path, raw_shard: Path) -> None:
    if raw_shard.exists():
        if raw_shard.is_symlink():
            target = raw_shard.resolve()
            raw_shard.unlink(missing_ok=True)
            if target.exists():
                target.unlink(missing_ok=True)
        else:
            raw_shard.unlink(missing_ok=True)
    cache_dir = raw_dir / ".cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        hub_dir = Path(hf_home) / "hub"
        if hub_dir.exists():
            for child in hub_dir.glob("models--*"):
                shutil.rmtree(child, ignore_errors=True)
        xet_dir = Path(hf_home) / "xet"
        if xet_dir.exists():
            shutil.rmtree(xet_dir, ignore_errors=True)


def _parse_shard_selection(raw: str | None, total: int) -> list[int]:
    if not raw:
        return list(range(1, total + 1))
    selected: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            selected.update(range(int(a), int(b) + 1))
        else:
            selected.add(int(part))
    result = sorted(i for i in selected if 1 <= i <= total)
    if not result:
        raise ValueError(f"No valid shard indices in '{raw}' (1..{total}).")
    return result


def _download_meta(repo_id: str, meta_dir: Path, meta_files: tuple[str, ...]) -> tuple[list[str], dict[str, str]]:
    meta_dir.mkdir(parents=True, exist_ok=True)
    idx_path = Path(hf_hub_download(repo_id=repo_id, filename=INDEX_FILE, local_dir=str(meta_dir)))
    index = json.loads(idx_path.read_text())
    weight_map: dict[str, str] = index["weight_map"]
    shard_names = list(dict.fromkeys(weight_map.values()))
    for fname in meta_files:
        try:
            hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(meta_dir))
        except Exception as exc:  # noqa: BLE001
            _log(f"WARN: could not download optional meta file {fname}: {exc}")
    return shard_names, weight_map


def _verify_single_file(path: Path, weight_map: dict[str, str], fmt: str, skip: str) -> dict:
    _log(f"Verifying {path} ...")
    header, data_start = _header(path)
    meta = header.pop("__metadata__", {})
    max_end = max((info["data_offsets"][1] for info in header.values()), default=0)
    actual_size = path.stat().st_size
    expected_size = data_start + max_end
    if actual_size != expected_size:
        raise RuntimeError(f"Size mismatch: actual={actual_size} != expected={expected_size}")

    skip_patterns = [re.compile(re.escape(p.strip()), re.IGNORECASE) for p in skip.split(",") if p.strip()]
    missing: list[str] = []
    f32_checked = 0
    moe_checked = 0
    bad_f32: list[str] = []
    bad_moe: list[str] = []

    for orig_key in sorted(weight_map):
        layer = orig_key.removesuffix(".weight")
        is_moe = orig_key.endswith(("W_gate_up", "W_down"))
        is_skipped = any(p.search(orig_key) for p in skip_patterns)
        if orig_key in header:
            if any(tok in orig_key for tok in ("router.weight", "mhc_attn.proj.weight", "mhc_mlp.proj.weight",
                                                 "final_linear_", "linear_g.weight", "norm.weight", "embedder",
                                                 "sinks")):
                if header[orig_key]["dtype"] != "F32":
                    bad_f32.append(f"{orig_key}={header[orig_key]['dtype']}")
                else:
                    f32_checked += 1
        elif f"{layer}.comfy_quant" in header and (
            f"{layer}.weight" in header or f"{layer}.weight_idx" in header or f"{layer}.weight_t4" in header
        ):
            if is_skipped:
                bad_f32.append(f"{orig_key}=QUANTIZED_SHOULD_SKIP")
            if is_moe:
                if f"{layer}.weight_t4" in header:
                    req_sfxs = (
                        "weight_t4", "weight_s_rel_t4", "weight_s_channel_t4", "weight_codebook_t4",
                        "weight_t2", "weight_s_rel_t2", "weight_s_channel_t2", "weight_codebook_qtip",
                        "weight_t1", "weight_s_rel_t1", "weight_s_channel_t1",
                        "weight_tier_id", "weight_tier_slot", "comfy_quant",
                    )
                elif f"{layer}.weight_idx" in header:
                    req_sfxs = ("weight_idx", "weight_signs", "weight_s_rel", "weight_s_channel", "weight_codebook_e8p", "comfy_quant")
                elif f"{layer}.weight_codebook_qtip" in header:
                    req_sfxs = ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook_qtip", "comfy_quant")
                else:
                    req_sfxs = ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook", "comfy_quant")
                for suffix in req_sfxs:
                    if f"{layer}.{suffix}" not in header:
                        bad_moe.append(f"missing {layer}.{suffix}")
                moe_checked += 1
        else:
            missing.append(orig_key)

    if missing:
        raise RuntimeError(f"Missing {len(missing)} original tensors, first 10: {missing[:10]}")
    if bad_f32:
        raise RuntimeError(f"Sensitive FP32 check failed: {bad_f32[:10]}")
    if bad_moe:
        raise RuntimeError(f"MoE check failed: {bad_moe[:10]}")

    # Spot-check marker JSON and read back 1 dense linear + 1 expert slice from W_down via os.pread
    # (avoids safe_open's copy-on-write mmap which fails with ENOMEM when file > RAM + swap).
    fd = os.open(str(path), os.O_RDONLY)
    try:
        dense_key = next((k for k in header if k.endswith(".comfy_quant") and "W_gate_up" not in k and "W_down" not in k), None)
        if dense_key:
            marker = json.loads(bytes(_pread_tensor(fd, data_start, header[dense_key]).tolist()))
            _log(f"  Sample dense marker {dense_key}: {marker}")
        moe_key = next((k for k in header if k.endswith("W_down.comfy_quant")), None)
        if moe_key:
            moe_marker = json.loads(bytes(_pread_tensor(fd, data_start, header[moe_key]).tolist()))
            _log(f"  Sample MoE marker {moe_key}: {moe_marker}")
            base = moe_key.removesuffix(".comfy_quant")
            mfmt = moe_marker.get("format", "")
            if mfmt == "dyn_124_qtip":
                tid = int(_pread_tensor(fd, data_start, header[f"{base}.weight_tier_id"], index0=0).item())
                tslot = int(_pread_tensor(fd, data_start, header[f"{base}.weight_tier_slot"], index0=0).item())
                if tid not in (1, 2, 4):
                    raise RuntimeError(f"Invalid tier_id {tid} in {base}")
                if tid == 1:
                    q1 = _pread_tensor(fd, data_start, header[f"{base}.weight_t1"], index0=tslot)
                    sr1 = _pread_tensor(fd, data_start, header[f"{base}.weight_s_rel_t1"], index0=tslot)
                    sc1 = _pread_tensor(fd, data_start, header[f"{base}.weight_s_channel_t1"], index0=tslot)
                    if not torch.isfinite(sc1).all() or not torch.isfinite(sr1.float()).all():
                        raise RuntimeError(f"Non-finite tier-1 values in {base}")
                    _log(f"  Verified Dynamic 1/2/4 expert 0 (tier=1, slot={tslot}): shape={tuple(q1.shape)}")
                elif tid == 2:
                    q2 = _pread_tensor(fd, data_start, header[f"{base}.weight_t2"], index0=tslot)
                    cb = _pread_tensor(fd, data_start, header[f"{base}.weight_codebook_qtip"])
                    sc2 = _pread_tensor(fd, data_start, header[f"{base}.weight_s_channel_t2"], index0=tslot)
                    if not torch.isfinite(cb).all() or not torch.isfinite(sc2).all():
                        raise RuntimeError(f"Non-finite tier-2 values in {base}")
                    _log(f"  Verified Dynamic 1/2/4 expert 0 (tier=2, slot={tslot}): shape={tuple(q2.shape)}")
                else:
                    q4 = _pread_tensor(fd, data_start, header[f"{base}.weight_t4"], index0=tslot)
                    cb4 = _pread_tensor(fd, data_start, header[f"{base}.weight_codebook_t4"])
                    sc4 = _pread_tensor(fd, data_start, header[f"{base}.weight_s_channel_t4"], index0=tslot)
                    if not torch.isfinite(cb4).all() or not torch.isfinite(sc4).all():
                        raise RuntimeError(f"Non-finite tier-4 values in {base}")
                    _log(f"  Verified Dynamic 1/2/4 expert 0 (tier=4, slot={tslot}): shape={tuple(q4.shape)}")
            elif mfmt == "qtip_tcq_2bit":
                sr_slice = _pread_tensor(fd, data_start, header[f"{base}.weight_s_rel"], index0=0)
                sc_slice = _pread_tensor(fd, data_start, header[f"{base}.weight_s_channel"], index0=0)
                q_slice = _pread_tensor(fd, data_start, header[f"{base}.weight"], index0=0)
                cb = _pread_tensor(fd, data_start, header[f"{base}.weight_codebook_qtip"])
                if not torch.isfinite(cb).all() or not torch.isfinite(sc_slice).all():
                    raise RuntimeError(f"Non-finite values in {base}")
                pk = q_slice.to(torch.int32)
                n_rows, nb = pk.shape
                b = torch.empty(n_rows, nb * 2, dtype=torch.int32)
                b[:, 0::2] = pk & 0xF
                b[:, 1::2] = (pk >> 4) & 0xF
                b_m1 = torch.nn.functional.pad(b[:, :-1], (1, 0), value=0)
                b_m2 = torch.nn.functional.pad(b[:, :-2], (2, 0), value=0)
                edges = ((b_m2 & 0x3) << 8) | (b_m1 << 4) | b
                gs = int(moe_marker["group_size"])
                back = (cb.float()[edges.long()].reshape(n_rows, nb * 4)
                        * sr_slice.float().repeat_interleave(gs, dim=-1) * sc_slice.float().unsqueeze(-1))
                if not torch.isfinite(back).all() or back.abs().sum() == 0:
                    raise RuntimeError(f"Reconstructed expert 0 of {base} is invalid (non-finite or zero).")
                _log(f"  Verified QTIP TCQ expert 0 reconstruction of {base}: shape={tuple(back.shape)}, norm={back.norm().item():.4f}")
            elif mfmt == "quip_e8p_2bit":
                sr_slice = _pread_tensor(fd, data_start, header[f"{base}.weight_s_rel"], index0=0)
                sc_slice = _pread_tensor(fd, data_start, header[f"{base}.weight_s_channel"], index0=0)
                idx_slice = _pread_tensor(fd, data_start, header[f"{base}.weight_idx"], index0=0)
                cb = _pread_tensor(fd, data_start, header[f"{base}.weight_codebook_e8p"])
                if not torch.isfinite(cb).all() or not torch.isfinite(sc_slice).all():
                    raise RuntimeError(f"Non-finite values in {base}")
                _log(f"  Verified QuIP# E8P expert 0 metadata of {base}: idx={tuple(idx_slice.shape)}, cb={tuple(cb.shape)}")
            else:
                sr_slice = _pread_tensor(fd, data_start, header[f"{base}.weight_s_rel"], index0=0)
                sc_slice = _pread_tensor(fd, data_start, header[f"{base}.weight_s_channel"], index0=0)
                q_slice = _pread_tensor(fd, data_start, header[f"{base}.weight"], index0=0)
                cb = _pread_tensor(fd, data_start, header[f"{base}.weight_codebook"])
                if not torch.isfinite(cb).all() or not torch.isfinite(sc_slice).all():
                    raise RuntimeError(f"Non-finite values in {base}")
                if "W4A8" in fmt:
                    from comfy_kitchen.backends.eager import w4a8_int8
                    from comfy_kitchen.tensor.w4a8_packed import _unpack_codes

                    n_rows = q_slice.shape[0]
                    k_cols = sr_slice.shape[1] * moe_marker["group_size"]
                    codes = _unpack_codes(q_slice, k_cols, 4)
                    levels = w4a8_int8._grid_levels(cb.float(), sr_slice)
                    back = torch.gather(
                        levels, -1, codes.reshape(n_rows, sr_slice.shape[1], moe_marker["group_size"]).long(),
                    ).reshape(n_rows, k_cols) * sc_slice.unsqueeze(-1)
                    if not torch.isfinite(back).all() or back.abs().sum() == 0:
                        raise RuntimeError(f"Reconstructed expert 0 of {base} is invalid (non-finite or zero).")
                    _log(f"  Verified expert 0 reconstruction of {base}: shape={tuple(back.shape)}, norm={back.norm().item():.4f}")
    finally:
        os.close(fd)

    result = {
        "file_bytes": actual_size,
        "tensor_count": len(header),
        "orig_keys_verified": len(weight_map),
        "f32_sensitive_verified": f32_checked,
        "moe_banks_verified": moe_checked,
        "metadata": meta,
    }
    _log(f"Verification PASSED: {json.dumps(result)}")
    return result


def _build_readme(repo_id: str, output_name: str, fmt: str, skip: str, stats: dict, verify: dict) -> str:
    before_gb = stats["bytes_before"] / 1e9
    after_gb = verify["file_bytes"] / 1e9
    return f"""---
license: other
license_name: magi-model-community-license
license_link: LICENSE
base_model: {repo_id}
pipeline_tag: text-to-video
tags:
  - video-generation
  - audio-generation
  - mixture-of-experts
  - comfyui
  - w4a8
  - quantized
  - safetensors
---

# {repo_id.split('/')[-1]} — {fmt} (Single Safetensors)

Quantized derivative of [`{repo_id}`](https://huggingface.co/{repo_id}) converted with **LatentFlow** to **`{fmt}`**
(`asym_w4a8_int8`, ConvRot group 256, group size 16, ComfyUI layout) and packed into a single `.safetensors` file.

## Summary

| Metric | Value |
| --- | --- |
| Source model | `{repo_id}` ({before_gb:.2f} GB BF16, 41 shards) |
| Output file | `{output_name}` ({after_gb:.2f} GB / {verify['file_bytes'] / (1024**3):.2f} GiB) |
| Format | `{fmt}` (`asym_w4a8_int8`, ComfyUI layout) |
| Tensors converted | {stats['converted']} |
| Tensors kept in float | {stats['kept']} |
| Mean relative weight error | {stats['mean_error']:.4%} |
| FP32 sensitive layers verified | {verify['f32_sensitive_verified']} |
| MoE banks verified | {verify['moe_banks_verified']} |

## Layers kept in float (skip list)

`{skip}`

Routers (`router.weight`), hyper-connections (`mhc_`), output heads (`final_linear`), attention gates (`linear_g`),
norms, embedders, and sinks remain in their original precision.

## License

This quantized derivative is distributed under the **MAGI Model Community License Agreement v1.0** (see `LICENSE` and `NOTICE`),
with modified weights derived from `{repo_id}`.
"""


def _upload_to_hf(
    upload_repo: str,
    private: bool,
    final_output: Path,
    meta_dir: Path,
    readme_text: str,
) -> None:
    api = HfApi()
    _log(f"Creating/checking HF repo {upload_repo} (private={private}) ...")
    api.create_repo(repo_id=upload_repo, repo_type="model", private=private, exist_ok=True)

    readme_path = meta_dir / "README.quantized.md"
    readme_path.write_text(readme_text)

    for local_name, remote_name in [
        ("LICENSE", "LICENSE"),
        ("NOTICE", "NOTICE"),
        ("audio_latent_stats.safetensors", "audio_latent_stats.safetensors"),
        ("magi2.json", "magi2.json"),
        ("README.quantized.md", "README.md"),
    ]:
        p = meta_dir / local_name
        if p.is_file():
            _log(f"Uploading {remote_name} ({p.stat().st_size} bytes) ...")
            api.upload_file(path_or_fileobj=str(p), path_in_repo=remote_name, repo_id=upload_repo, repo_type="model")

    expected_size = final_output.stat().st_size
    _log(f"Uploading {final_output.name} ({expected_size / (1024**3):.2f} GiB) with HF Xet ...")
    t0 = time.time()
    api.upload_file(
        path_or_fileobj=str(final_output),
        path_in_repo=final_output.name,
        repo_id=upload_repo,
        repo_type="model",
        commit_message=f"Upload {final_output.name} (LatentFlow quantized)",
    )
    elapsed = time.time() - t0
    _log(f"Upload complete in {elapsed / 60:.1f} min. Verifying remote file size ...")

    entries = {e.path: getattr(e, "size", None) for e in api.list_repo_tree(repo_id=upload_repo, repo_type="model")}
    remote_size = entries.get(final_output.name)
    if remote_size != expected_size:
        raise RuntimeError(f"Remote size mismatch for {final_output.name}: remote={remote_size} != local={expected_size}")
    _log(f"Remote verification PASSED: {upload_repo}/{final_output.name} = {remote_size} bytes")


def main() -> int:
    parser = argparse.ArgumentParser(description="Streaming shard-by-shard HF quantization with LatentFlow")
    parser.add_argument("--repo-id", required=True, help="Source HF repo id (e.g. sand-ai/MAGI-2)")
    parser.add_argument("--output", required=True, help="Output single .safetensors path")
    parser.add_argument("--format", dest="fmt", default="W4A8 int", help="LatentFlow quantization format")
    parser.add_argument("--skip", default=DEFAULT_SKIP, help="Comma-separated layer substrings to keep in float")
    parser.add_argument("--work-dir", required=True, help="Working directory for temp raw/converted shards")
    parser.add_argument("--upload-repo", default=None, help="Destination HF repo id (optional)")
    parser.add_argument("--private", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shards", default=None, help="Optional 1-indexed shard subset, e.g. '1,4' or '1-5'")
    parser.add_argument("--skip-join", action="store_true", help="Do not join shards into single file")
    parser.add_argument("--skip-upload", action="store_true", help="Do not upload to Hugging Face")
    parser.add_argument("--verify-and-upload-only", action="store_true", help="Verify existing --output and upload using saved stats.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hessian-dir", type=Path, default=None, help="Optional folder with layer_XX.safetensors Hessians for QuIP# E8P LDLQ")
    args = parser.parse_args()

    work_dir = Path(args.work_dir).resolve()
    meta_dir = work_dir / "meta"
    raw_dir = work_dir / "raw"
    parts_dir = work_dir / "parts"
    final_output = Path(args.output).resolve()
    for d in (meta_dir, raw_dir, parts_dir, final_output.parent):
        d.mkdir(parents=True, exist_ok=True)

    if args.verify_and_upload_only:
        index = json.loads((meta_dir / INDEX_FILE).read_text())
        weight_map = index["weight_map"]
        agg = json.loads((work_dir / "stats.json").read_text())
        verify = _verify_single_file(final_output, weight_map, args.fmt, args.skip)
        (work_dir / "verify.json").write_text(json.dumps(verify, indent=2))
        if args.upload_repo and not args.skip_upload:
            readme = _build_readme(args.repo_id, final_output.name, args.fmt, args.skip, agg, verify)
            _upload_to_hf(args.upload_repo, args.private, final_output, meta_dir, readme)
        _log("ALL DONE!")
        return 0

    device = torch.device(args.device)
    _log(f"Starting streaming quantization: repo={args.repo_id}, format={args.fmt}, device={device}, free={_disk_free_gb(work_dir):.1f} GiB")

    shard_names, weight_map = _download_meta(args.repo_id, meta_dir, DEFAULT_META_FILES)
    total = len(shard_names)
    selected = _parse_shard_selection(args.shards, total)
    _log(f"Found {total} shards ({len(weight_map)} keys). Processing {len(selected)} shard(s): {selected}")

    all_stats: list[dict] = []
    for idx in selected:
        shard_name = shard_names[idx - 1]
        out_shard = parts_dir / shard_name
        done_file = parts_dir / f"{shard_name}.done"

        if out_shard.is_file() and done_file.is_file():
            st = json.loads(done_file.read_text())
            _log(f"[{idx:02d}/{total:02d}] SKIP (cached) {shard_name}: {st['bytes_before']/1e9:.2f} -> {st['bytes_after']/1e9:.2f} GB, err={st['mean_error']:.4%}")
            all_stats.append(st)
            continue

        t0 = time.time()
        _log(f"[{idx:02d}/{total:02d}] Downloading {shard_name} (free={_disk_free_gb(work_dir):.1f} GiB) ...")
        raw_shard = Path(hf_hub_download(repo_id=args.repo_id, filename=shard_name, local_dir=str(raw_dir)))
        dl_s = time.time() - t0

        tmp_out = parts_dir / f"{shard_name}.tmp"
        tmp_out.unlink(missing_ok=True)
        t1 = time.time()
        res = convert_file(raw_shard, tmp_out, args.fmt, args.skip, device, hessian_dir=args.hessian_dir)
        conv_s = time.time() - t1

        tmp_out.replace(out_shard)
        st = {
            "shard": shard_name,
            "converted": res.converted,
            "kept": res.kept,
            "bytes_before": res.bytes_before,
            "bytes_after": res.bytes_after,
            "mean_error": res.mean_error,
            "dl_s": round(dl_s, 1),
            "conv_s": round(conv_s, 1),
            "file_bytes": out_shard.stat().st_size,
        }
        done_file.write_text(json.dumps(st, indent=2))
        all_stats.append(st)

        _cleanup_download(raw_dir, raw_shard)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        _log(
            f"[{idx:02d}/{total:02d}] DONE {shard_name}: "
            f"{res.bytes_before/1e9:.2f} -> {res.bytes_after/1e9:.2f} GB | "
            f"conv={res.converted} kept={res.kept} err={res.mean_error:.4%} | "
            f"dl={dl_s:.1f}s q={conv_s:.1f}s | free={_disk_free_gb(work_dir):.1f} GiB"
        )

    # Aggregate stats across all available .done files
    done_stats = []
    for name in shard_names:
        dp = parts_dir / f"{name}.done"
        if dp.is_file():
            done_stats.append(json.loads(dp.read_text()))
    total_conv = sum(s["converted"] for s in done_stats)
    total_kept = sum(s["kept"] for s in done_stats)
    total_before = sum(s["bytes_before"] for s in done_stats)
    total_after = sum(s["bytes_after"] for s in done_stats)
    weighted_err = (
        sum(s["mean_error"] * s["converted"] for s in done_stats) / max(1, total_conv)
        if done_stats else 0.0
    )
    agg = {
        "shards_done": len(done_stats),
        "shards_total": total,
        "converted": total_conv,
        "kept": total_kept,
        "bytes_before": total_before,
        "bytes_after": total_after,
        "mean_error": weighted_err,
    }
    _log(f"Aggregate stats ({agg['shards_done']}/{total} shards): {json.dumps(agg)}")
    (work_dir / "stats.json").write_text(json.dumps(agg, indent=2))

    if args.skip_join:
        _log("--skip-join specified; stopping after shard conversion.")
        return 0

    missing_parts = [name for name in shard_names if not (parts_dir / name).is_file()]
    if missing_parts:
        raise RuntimeError(f"Cannot join: missing {len(missing_parts)} converted shard(s), e.g. {missing_parts[:5]}")

    shards_to_join = [parts_dir / name for name in shard_names]
    _log(f"Joining {len(shards_to_join)} shards into {final_output} (free={_disk_free_gb(work_dir):.1f} GiB) ...")
    t_join = time.time()
    joined_size = join_shards(
        shards_to_join,
        final_output,
        remove=True,
        metadata={"base_model": args.repo_id, "converted_by": "LatentFlow", "weight_format": args.fmt},
    )
    _log(f"Joined {joined_size / (1024**3):.2f} GiB in {(time.time() - t_join)/60:.1f} min (free={_disk_free_gb(work_dir):.1f} GiB)")

    for name in shard_names:
        (parts_dir / f"{name}.done").unlink(missing_ok=True)

    verify = _verify_single_file(final_output, weight_map, args.fmt, args.skip)
    (work_dir / "verify.json").write_text(json.dumps(verify, indent=2))

    if args.upload_repo and not args.skip_upload:
        readme = _build_readme(args.repo_id, final_output.name, args.fmt, args.skip, agg, verify)
        _upload_to_hf(args.upload_repo, args.private, final_output, meta_dir, readme)

    _log("ALL DONE!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
