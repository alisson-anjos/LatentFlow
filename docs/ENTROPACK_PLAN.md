# EntroPack (`E8` Lattice + `tile-rANS`) Integration Plan

> **Status:** **MAGI-2 LoRA/Distill training live on `main` (`bd91066`)** — generic quantization engine (`quantize.py`) & `comfy_files.py` integration remain planned.

## Implemented (MAGI-2 Training)
- **`backend/latentflow/models/common/entropack.py`:** cross-platform reader (POSIX `os.pread` / Windows `O_BINARY` + locked `lseek+read`), sharded & unified single-file `.safetensors` support, lazy `entropack` import, zero-sync CPU header cache, `EntroPackLinear` + `FrozenEntroPackMoEExpertFn` (keeps only compressed `uint8` blobs in autograd context).
- **`backend/latentflow/models/magi2/transformer.py` & `backend/latentflow/training/backends/magi2.py`:** `attach_entropack_streamer()`, per-slab `64E` reuse across active experts in each head, auto-detection (`quantization == "entropack"` or `is_entropack_path()`), and `quantized_format` LoRA metadata.
- **Templates:** `templates/56_magi2_entropack_video_lora.json` (Style/Video, `rank=32`), `templates/57_magi2_entropack_character_lora.json` (Character, `rank=64`, `lr=8e-5`), and `templates/58_magi2_entropack_video_distill.json` (Few-Step Distill, `rank=32`, `sigma_grid` + `base_distillation`).
- **Explicit trainable layers (`target_modules`):** attention (`linear_qkv`, `linear_proj`), MoE `split_linear` / `merge_linear`, `shared_gate_up_proj` / `shared_down_proj`, and dense `gate_up_proj` / `down_proj` (all `147,456` routed MoE experts stay frozen so LoRAs stay `~100–400 MB` and portable across `W4A8`, `QTIP 2-bit`, and `EntroPack`).
- **Verified:** `backend/tests/test_entropack_training.py` passes **3/3** on RTX 5090 (`torch 2.14.0+cu130` + `entropack 0.1.10`) with finite nonzero LoRA gradients. Not yet verified: full-scale 482B real-video training quality run.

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
