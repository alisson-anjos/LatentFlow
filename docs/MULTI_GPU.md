# Multi-GPU Training (Native Pure PyTorch)

> Back to [Documentation Index](./INDEX.md) · [README](../README.md)

LatentFlow implements **native, single-process PyTorch multi-GPU training** with zero external wrapper frameworks (`diffusers`, `peft`, or `accelerate`). Both strategies work across **all 6 native foundation model families** and preserve full `autograd` gradients, quantization, and `.safetensors` checkpoint resume.

---

## Choosing a Strategy

Select the strategy on the **Trainer Engine** node (`Multi-GPU Strategy` + `GPU Count`):

| Property | `pytorch_block_parallel` (Model / Block Distribution) | `pytorch_data_parallel` (Native Replicated DDP) |
| :--- | :--- | :--- |
| **Primary Goal** | Fit huge 22B–33B DiTs and cut per-GPU VRAM across multiple GPUs | Scale effective batch size and dataset throughput across GPUs |
| **Weight Placement** | Transformer blocks are split sequentially across `cuda:0 .. cuda:N-1` (`BlockDevices`) | Each GPU holds a full replica of the transformer and adapters |
| **Effective Batch** | `batch_size * grad_accum` | `batch_size * grad_accum * num_gpus` |
| **Quantization Support** | `int8convrot`, `fp8_e4m3`, `fp8_scaled`, `nf4 (QLoRA)`, `qint8 (quanto)`, `bf16` | Quantized or `bf16` replicas per GPU |
| **Aux Losses / RL / Fused Optimizers** | Supported (runs in a single process across devices) | Not yet supported (`aux` losses, `GRPO`, fused optimizers require `single_gpu` or `pytorch_block_parallel`) |
| **CPU Block Offloading** | Cannot be combined with CPU swap (`block_swap_layers = 0` required) | Independent per replica |
| **Supported Backends** | All 6 native families (FLUX.2, MiniMax-H3 Image/Video, Qwen-Image-2.1, MOSS-Image, LTX-2.5) | Native backends + replica gradient sum & weight broadcast |

---

## How `pytorch_block_parallel` Works

When `pytorch_block_parallel` is selected (`training/memory/block_devices.py`):

```mermaid
flowchart LR
    Inputs["Batch / Conditioning / Timesteps on cuda:0"] --> Stem["Top-level Projections & Embeddings (cuda:0)"]
    Stem --> G0["Blocks 0 .. k-1 + LoRA & Assistant Hooks (cuda:0)"]
    G0 -->|"Activations transferred with autograd"| G1["Blocks k .. n-1 + LoRA & Assistant Hooks (cuda:1 .. N-1)"]
    G1 -->|"Activations return to cuda:0"| Head["Final Norm & Velocity Head (cuda:0)"]
    Head --> Loss["Loss + Backward across all GPUs"]
    Loss --> Opt["Multi-GPU Safe Optimizer Step (Automagic / CAME / Muon / AdamW)"]
```

- **Device-aware LoRA & Frozen Assistant Hooks:** `LoRALinear` (`models/common/lora.py`) inspects quantized `.stored.device` directly without triggering dequantization, and frozen `Assistant` / Context LoRA hooks (`models/common/assistant.py`) match both parameter and buffer devices (including bias-free `ConvRotLinear`).
- **Recursive Container Transfers:** `move_tree` handles tensors, tuples, lists, dicts, and `dataclass` streams (required by dual video+audio streams in **LTX-2.5**).
- **Per-GPU Telemetry:** Peak VRAM is reset and logged per GPU (`per_gpu=[GPU0, GPU1, ...]`) during training.

---

## Model Support & Verified 2× NVIDIA A40 Benchmarks

All 6 pure-PyTorch backends advertise `supports_block_parallel = True` and have been executed across **2× NVIDIA A40 (46 GB each)**:

| Model Family | Verified Configuration | Parameter Split (`cuda:0` / `cuda:1`) | Peak VRAM (GPU 0 / GPU 1) | Step Time (step 1 → 2) | Extras Verified |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FLUX.2 Klein 4B** | Real `bf16` (1-GPU vs 2-GPU benchmark, 512×512) | Distributed double + single blocks | `5.20` / `3.34` GiB *(vs `8.32` GiB on 1 GPU, `-37.5%`)* | `1.59 s` *(vs `1.60 s` on 1 GPU)* | Save & resume with optimizer state on real FLUX run |
| **FLUX.2 Klein 4B (FP8)** | Real `bf16` quantized on-the-fly to `fp8_e4m3` + GC | `112` / `48` | `3.52` / `2.16` GiB | `1492 ms` → `879 ms` | Per-GPU quantization via `place_blocks_across_devices` |
| **MiniMax-H3-Image** | Real `int8convrot` + V1 Assistant (208 layers) + GC | `216` / `200` | `11.73` / `10.17` GiB | `2462 ms` → `1592 ms` | `Automagic`, `Muon`, `AdamW8bit`, `save_lora`/`load_lora` (208 layers), `assistant_off()` |
| **MiniMax-H3-Image (`CAME`)** | Real `int8convrot` + V1 Assistant + `CAME 5e-5` + `clean_end_likeness` + `auto->off` GC | Distributed across both GPUs | `14.23` / `12.68` GiB | `2839 ms` → `2080 ms` | Progressive `sigma_grid` weighting |
| **MiniMax-H3-Video (FL2VA)** | Real `int8convrot` + V3 Assistant (208 layers) + GC | `216` / `200` | `11.83` / `10.27` GiB | `2282 ms` → `1327 ms` | Joint video + supervised audio loss |
| **MOSS-Image** | Real `bf16` (`OpenMOSS-Team/MOSS-Image-SFT`) + GC | `252` / `252` | `5.61` / `4.92` GiB | `1660 ms` → `1057 ms` | Finite multi-GPU step updates |
| **LTX-2.5** | Real 22B `int8convrot` + GC (video + audio streams) | `1344` / `1344` | `12.52` / `9.85` GiB | `4682 ms` → `3604 ms` | Dataclass stream transfers + `extra_loss` |
| **Qwen-Image-2.1** | 4-layer structural config + GC on 2× A40 *(full weights not cached locally)* | `28` / `28` | `0.023` / `0.021` GiB | `932 ms` → `72 ms` | `save_lora`/`load_lora` (28 layers) |

> **Honest scope notes:** Hardware verification so far covers **2× NVIDIA A40** GPUs and unit tests across simulated multi-device graphs (`backend/tests/test_block_parallel_all.py`, `backend/tests/test_data_parallel.py`). Three-to-eight GPU topologies, `Qwen-Image-2.1` full 7B weights in multi-GPU, and RTX 5090 multi-GPU configurations are not yet hardware-benchmarked.

---

## Quick Setup in the Studio UI

1. Open any training workflow (or pick a template in **Templates**).
2. On **Trainer Engine**, set **Multi-GPU Strategy** to `pytorch_block_parallel` *(split large models across GPUs)* or `pytorch_data_parallel` *(replicate for larger effective batch)*, and set **GPU Count** (`2`, etc.).
3. On **Generative Backbone (`DiTModelNode`)**:
   - Keep **Training Offloading** at `none` (`block_swap_layers = 0`) when using `pytorch_block_parallel`.
   - Optionally set **Grad Checkpoint Mode** to `auto` or `partial_50` when VRAM headroom allows for faster steps.
4. Ensure `CUDA_VISIBLE_DEVICES` exposes all desired GPUs before starting LatentFlow.
