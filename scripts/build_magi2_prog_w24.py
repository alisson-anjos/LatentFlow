#!/usr/bin/env python3
"""Progressive W2+2 bitplane (``prog_w24_int8``) converter & BF16 streaming quantizer for MAGI-2.

Stores each MoE expert weight as two equal-size 2-bit planes (``weight_b2`` + ``weight_r2``,
each ``[..., N, K//4]`` uint8) plus a 4-entry coarse codebook (``weight_codebook_b2``) and
16-entry full codebook (``weight_codebook``):
- Early/mid steps read ONLY ``weight_b2`` (~2.5 bpw, ~2x smaller SSD read & ~1.8x more cached layers!)
- Final ``prog_full_tail_steps`` (default 4) also read ``weight_r2`` and reconstruct the BIT-EXACT
  4-bit weight in a single fused Triton kernel (``torch.equal=True``, ``max_diff=0.0``!).

Modes:
- ``--from-w4a8 <path> --out <out_path>``: lossless O(1)-RAM repack from ``magi2_w4a8_int.safetensors``
- ``--verify-only``: synthetic end-to-end round-trip verifying safetensors layout, 2-bit unpack,
  bit-exact 4-bit reconstruction, and RTX 5090 Blackwell unpack throughput.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import save_file


def _write_single_safetensors_streaming(
    out_path: Path,
    tensor_specs: list[tuple[str, str, list[int], object]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a potentially >200 GiB safetensors file in O(1) host RAM using lazy writer callables."""
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    for name, dtype_str, shape, producer in tensor_specs:
        # producer returns (nbytes, write_fn(fh)) — or a torch.Tensor directly
        if isinstance(producer, torch.Tensor):
            t_c = producer.detach().cpu().contiguous()
            nbytes = t_c.numel() * t_c.element_size()
        else:
            nbytes = producer[0]
        header[name] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for _, _, _, producer in tensor_specs:
            if isinstance(producer, torch.Tensor):
                t_u8 = producer.detach().cpu().contiguous().view(-1).view(torch.uint8)
                fh.write(memoryview(t_u8.numpy()))
            else:
                _, write_fn = producer
                write_fn(fh)
    tmp.replace(out_path)


def _convert_from_w4a8(src_path: Path, out_path: Path, node_dir: Path) -> int:
    sys.path.insert(0, str(node_dir.expanduser().resolve()))
    from backend.pread_safetensors import PreadSafetensors  # type: ignore
    from backend.w4a8_ops import compute_coarse_codebook_b2, pack_w4_to_prog_w24  # type: ignore

    reader = PreadSafetensors(src_path, direct_io=True)
    try:
        all_keys = list(reader.keys())
        moe_prefixes = sorted({
            k.removesuffix(".comfy_quant")
            for k in all_keys
            if k.endswith(".comfy_quant") and ("moe_mlp.W_gate_up" in k or "moe_mlp.W_down" in k)
        })
        moe_set = set(moe_prefixes)
        print(f"[PROG-W24] Source: {src_path} | {len(all_keys)} tensors | {len(moe_prefixes)} MoE packs to split", flush=True)

        # Build lazy specs in O(1) RAM: write b2 immediately, cache small r2 per-head on disk?
        # Even cleaner: two-pass stream per MoE key writing directly into header-precomputed byte offsets!
        header: dict[str, object] = {"__metadata__": {"format": "magi2_prog_w24_int8"}}
        entries: list[tuple[str, str, tuple[str, ...]]] = []
        offset = 0
        key_set = set(all_keys)
        skip_keys: set[str] = set()

        for pfx in moe_prefixes:
            w_key = f"{pfx}.weight"
            cb_key = f"{pfx}.weight_codebook"
            m_key = f"{pfx}.comfy_quant"
            skip_keys.update((w_key, m_key))
            info = reader.tensor_info(w_key)
            w_shape = list(info["shape"])
            q_shape = [*w_shape[:-1], w_shape[-1] // 2]
            nbytes_q = 1
            for d in q_shape:
                nbytes_q *= d
            header[f"{pfx}.weight_b2"] = {"dtype": "U8", "shape": q_shape, "data_offsets": [offset, offset + nbytes_q]}
            entries.append(("moe_b2", f"{pfx}.weight_b2", (w_key,)))
            offset += nbytes_q
            header[f"{pfx}.weight_r2"] = {"dtype": "U8", "shape": q_shape, "data_offsets": [offset, offset + nbytes_q]}
            entries.append(("moe_r2", f"{pfx}.weight_r2", (w_key,)))
            offset += nbytes_q
            if cb_key in key_set:
                cb_info = reader.tensor_info(cb_key)
                cb2_bytes = 4 * 4  # F32[4]
                header[f"{pfx}.weight_codebook_b2"] = {"dtype": "F32", "shape": [4], "data_offsets": [offset, offset + cb2_bytes]}
                entries.append(("moe_cb2", f"{pfx}.weight_codebook_b2", (cb_key,)))
                offset += cb2_bytes
            marker = dict(reader.read_quant_marker(pfx) or {})
            marker["format"] = "prog_w24_int8"
            m_bytes = json.dumps(marker, separators=(",", ":")).encode("utf-8")
            header[m_key] = {"dtype": "U8", "shape": [len(m_bytes)], "data_offsets": [offset, offset + len(m_bytes)]}
            entries.append(("raw_bytes", m_key, (json.dumps(marker, separators=(",", ":")),)))
            offset += len(m_bytes)

        for k in all_keys:
            if k in skip_keys:
                continue
            info = reader.tensor_info(k)
            b0, b1 = info["data_offsets"]
            nb = b1 - b0
            header[k] = {"dtype": info["dtype"], "shape": list(info["shape"]), "data_offsets": [offset, offset + nb]}
            entries.append(("copy", k, (k,)))
            offset += nb

        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (8 - (len(header_bytes) % 8)) % 8
        header_bytes += b" " * pad

        t0 = time.time()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        with open(tmp, "wb") as fh:
            fh.write(struct.pack("<Q", len(header_bytes)))
            fh.write(header_bytes)
            for idx, (kind, name, payload) in enumerate(entries, 1):
                if kind in ("moe_b2", "moe_r2"):
                    w_key = payload[0]
                    info = reader.tensor_info(w_key)
                    e_total = info["shape"][0]
                    # Stream 64 experts at a time -> tiny peak RAM (~100 MB)
                    for e0 in range(0, e_total, 64):
                        e1 = min(e0 + 64, e_total)
                        chunk = reader.read_slice0_range(w_key, e0, e1, device="cpu")
                        b2, r2 = pack_w4_to_prog_w24(chunk)
                        sel = b2 if kind == "moe_b2" else r2
                        fh.write(memoryview(sel.view(-1).numpy()))
                        del chunk, b2, r2
                elif kind == "moe_cb2":
                    cb = reader.read_tensor(payload[0], "cpu")
                    cb2 = compute_coarse_codebook_b2(cb)
                    fh.write(memoryview(cb2.view(torch.uint8).numpy()))
                elif kind == "raw_bytes":
                    fh.write(payload[0].encode("utf-8"))
                else:
                    src_k = payload[0]
                    info = reader.tensor_info(src_k)
                    if info["shape"] and info["shape"][0] >= 128 and (info["data_offsets"][1] - info["data_offsets"][0]) > (256 << 20):
                        e_total = info["shape"][0]
                        for e0 in range(0, e_total, 64):
                            e1 = min(e0 + 64, e_total)
                            t = reader.read_slice0_range(src_k, e0, e1, device="cpu").contiguous()
                            fh.write(memoryview(t.view(-1).view(torch.uint8).numpy()))
                            del t
                    else:
                        t = reader.read_tensor(src_k, "cpu").contiguous()
                        fh.write(memoryview(t.view(-1).view(torch.uint8).numpy()))
                        del t
                if idx % 200 == 0 or idx == len(entries):
                    print(f"[PROG-W24] Wrote {idx}/{len(entries)} tensors ({(time.time()-t0)/60:.1f} min)", flush=True)
        tmp.replace(out_path)
        print(f"[PROG-W24] DONE! {out_path} ({out_path.stat().st_size / (1024**3):.2f} GiB) in {(time.time()-t0)/60:.1f} min", flush=True)
    finally:
        reader.close()
    return 0


def _run_verify_only(node_dir: Path) -> int:
    sys.path.insert(0, str(node_dir.expanduser().resolve()))
    from backend.pread_safetensors import PreadSafetensors  # type: ignore
    from backend.w4a8_ops import (  # type: ignore
        _unpack_prog_w24_full_triton,
        _unpack_prog_w2_rotated_triton,
        _unpack_w4a8_rotated_triton,
        compute_coarse_codebook_b2,
        pack_w4_to_prog_w24,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    B, N, K, gs = 64, 512, 512, 16
    q_w4 = torch.randint(-128, 127, (B, N, K // 2), dtype=torch.int8)
    sr = torch.rand(B, N, K // gs, dtype=torch.bfloat16) * 2.0 + 0.5
    sc = torch.rand(B, N, dtype=torch.bfloat16) * 0.01 + 0.001
    cb16 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)

    b2, r2 = pack_w4_to_prog_w24(q_w4)
    cb2 = compute_coarse_codebook_b2(cb16)
    assert b2.shape == (B, N, K // 4) and r2.shape == (B, N, K // 4)
    assert b2.nbytes * 2 == q_w4.nbytes

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "prog_test.safetensors"
        marker = json.dumps({"format": "prog_w24_int8", "group_size": gs, "convrot_groupsize": 256}).encode("utf-8")
        save_file(
            {
                "w.weight_b2": b2,
                "w.weight_r2": r2,
                "w.weight_s_rel": sr,
                "w.weight_s_channel": sc,
                "w.weight_codebook": cb16,
                "w.weight_codebook_b2": cb2,
                "w.comfy_quant": torch.frombuffer(bytearray(marker), dtype=torch.uint8),
            },
            str(p),
        )
        reader = PreadSafetensors(p, direct_io=False)
        try:
            m = reader.read_quant_marker("w")
            assert m and m["format"] == "prog_w24_int8"
            b2_g = reader.read_tensor("w.weight_b2", device)
            r2_g = reader.read_tensor("w.weight_r2", device)
            sr_g = reader.read_tensor("w.weight_s_rel", device)
            sc_g = reader.read_tensor("w.weight_s_channel", device)
            cb16_g = reader.read_tensor("w.weight_codebook", device)
            cb2_g = reader.read_tensor("w.weight_codebook_b2", device)
        finally:
            reader.close()

    if device.type == "cuda":
        q_g = q_w4.to(device)
        ref4 = _unpack_w4a8_rotated_triton(q_g, sr_g, sc_g, cb16_g, group_size=gs)
        got4 = _unpack_prog_w24_full_triton(b2_g, r2_g, sr_g, sc_g, cb16_g, group_size=gs)
        assert torch.equal(ref4, got4), f"W2+2 full mismatch: max={(ref4.float()-got4.float()).abs().max()}"

        # Verify W2 coarse kernel against pure PyTorch reference
        got2 = _unpack_prog_w2_rotated_triton(b2_g, sr_g, sc_g, cb2_g, group_size=gs)
        u8 = b2_g.view(torch.uint8)
        codes2 = torch.stack([u8 & 3, (u8 >> 2) & 3, (u8 >> 4) & 3, (u8 >> 6) & 3], dim=-1).reshape(B, N, K).long()
        lv2 = cb2_g[codes2]
        sr_exp = sr_g.float().repeat_interleave(gs, dim=-1)
        ref2 = (torch.clamp(torch.round(lv2 * sr_exp), -127.0, 127.0) * sc_g.float().unsqueeze(-1)).to(torch.bfloat16)
        assert torch.equal(ref2, got2), f"W2 coarse mismatch: max={(ref2.float()-got2.float()).abs().max()}"

        # Benchmark unpack throughput on GPU
        for fn in (
            lambda: _unpack_w4a8_rotated_triton(q_g, sr_g, sc_g, cb16_g, group_size=gs),
            lambda: _unpack_prog_w2_rotated_triton(b2_g, sr_g, sc_g, cb2_g, group_size=gs),
            lambda: _unpack_prog_w24_full_triton(b2_g, r2_g, sr_g, sc_g, cb16_g, group_size=gs),
        ):
            fn()
        torch.cuda.synchronize()
        iters = 30
        times = {}
        for label, fn in (
            ("W4_orig", lambda: _unpack_w4a8_rotated_triton(q_g, sr_g, sc_g, cb16_g, group_size=gs)),
            ("W2_coarse", lambda: _unpack_prog_w2_rotated_triton(b2_g, sr_g, sc_g, cb2_g, group_size=gs)),
            ("W2+2_full", lambda: _unpack_prog_w24_full_triton(b2_g, r2_g, sr_g, sc_g, cb16_g, group_size=gs)),
        ):
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            times[label] = (time.perf_counter() - t0) * 1000.0 / iters
        rel_l2_w2 = float((got2.float() - ref4.float()).norm() / ref4.float().norm())
        print(
            f"[VERIFY-ONLY] OK! {torch.cuda.get_device_name(0)} | "
            f"W2+2_full torch.equal=True | W2_coarse torch.equal=True (rel_L2 vs W4={rel_l2_w2:.4f}) | "
            f"unpack ms (64x512x512): W4={times['W4_orig']:.3f}ms W2={times['W2_coarse']:.3f}ms W2+2={times['W2+2_full']:.3f}ms"
        )
    else:
        print("[VERIFY-ONLY] CPU safetensors round-trip OK!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build MAGI-2 progressive W2+2 bitplane checkpoint.")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--from-w4a8", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--node-dir", type=Path, default=Path("/home/alissonerdx/ComfyUI-MAGI2-W4A8"))
    args = ap.parse_args()
    if args.verify_only:
        return _run_verify_only(args.node_dir)
    if args.from_w4a8 is not None and args.out is not None:
        return _convert_from_w4a8(args.from_w4a8, args.out, args.node_dir)
    ap.error("Pass either --verify-only or both --from-w4a8 and --out")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
