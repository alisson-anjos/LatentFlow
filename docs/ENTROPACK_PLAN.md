# EntroPack (`E8` Lattice + `tile-rANS`) Integration Plan

> **Status:** MAGI-2 few-step distillation reads EntroPack weights (templates 59 and 60, see [MAGI2_DMD2.md](MAGI2_DMD2.md)). The generic quantization engine (`quantize.py`) and `comfy_files.py` integration remain planned.

## Implemented (MAGI-2)
- **`models/common/entropack.py`:** reader for sharded folders and single files on Linux and Windows, with part of the model kept in RAM.
- **`models/magi2/weights.py`:** gives the model one layer at a time; only the experts that are used are decoded.
- **Training:** LoRAs on attention and the shared expert. Routed experts stay frozen.

## Why EntroPack Fits LatentFlow
- [`modelscope/entropack`](https://github.com/modelscope/entropack) (`Apache-2.0`, [arXiv:2609.34185](https://arxiv.org/abs/2609.34185)) is generic across any `nn.Linear` / MoE architecture (not MAGI-2-specific).
- Supports continuous `target_bpp` (`0.001–11.0`), plus **`bf16`**, **`fp8`** (`CompressedFP8Linear`), and **`int8` + `ConvRot-256`** (`CompressedINT8Linear`, `sm_80+`), as well as **LoRA / QLoRA fine-tuning**.
- Encodes `463.9B` MAGI-2 MoE params in **`~1.6 min` of GPU compute** (I/O-bound in practice).
- Measured on `sand-ai/MAGI-2` (`L10`, `E=64 × 64 tok/E`, RTX A6000): **`EntroPack 3.4b + LDLQ` (`207.2 GB`)** beats `W4A8` (`255.5 GB`) in quality (`ht_l2 = 0.1062` vs `0.1134`), size (**`-48.3 GB`**), and real end-to-end streaming latency (`8.39 ms` vs `8.84 ms` W4A8 lower bound excluding dequant).

## Planned Integration Points
1. **Generic helper:** `backend/latentflow/models/common/entropack.py`
   - **Lazy import** of `entropack` (never force `torch` downgrades; install via `pip install cupy-cuda12x` / `cupy-cuda13x` + `pip install --no-deps entropack`).
   - Contiguous `uint8` slab format (`<key>.ep_slab_{c:03d}` + `__metadata__.entropack_meta`) matching `MAGI-2-ComfyUI/backend/entropack_ops.py`.
2. **Quantizer engine & streaming CLI:** `backend/latentflow/engine/model_tools/quantize.py` and `scripts/quantize_hf_streaming.py`
   - Add `--format entropack` with `--target-bpp`, `--non-moe-bpp` (default `6.0`), `--chunk-experts` (default `64` for MoE), `--linear-type` (`default` | `int8` + `ConvRot-256` | `fp8`), `--multi-bpps` (single-pass multi-tier conversion), and `--revision` (upload directly to a Hugging Face branch while unlinking resolved `hub/blobs/` files).
3. **Generic loader:** `backend/latentflow/models/common/comfy_files.py`
   - Detect `magi2_entropack_v1` / generic `entropack_v1` indices cleanly without changing `w3a8/w4a8/w5a8/w6a8`, `quip_e8p_2bit`, or `qtip_tcq_2bit` paths.
   - Add optional `CompressedINT8Linear(use_convrot=True, convrot_groupsize=256)` path reusing LatentFlow's existing `ConvRot-256`.
4. **UI template:** `templates/21_quantize_model.json`
   - Expose `EntroPack (E8 + tile-rANS)` as a generic model quantization option with continuous `target_bpp`, `non_moe_bpp`, `chunk_experts`, and `linear_type`.
5. **Training / QLoRA:**
   - Leverage `EntroPack`'s native LoRA / QLoRA support for low-VRAM training directly on `2.0b–3.4b` compressed weights.
6. **Tests:** `backend/tests/test_entropack.py`
   - Round-trip `compress -> save_file -> safe_open -> decompress` asserting `actual_bpp`, `finite=True`, and `rel_l2` bounds.

## Start Gate
- Begin implementation once real side-by-side videos from `entropack_2.3b_sharded` and `entropack_3.4b_sharded` (`MAGI-2-ComfyUI@entropack`) pass quality review against `QTIP 2-bit` / `W4A8`.
