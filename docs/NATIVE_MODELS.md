# Native Models (pure PyTorch)

> Back to [Documentation Index](./INDEX.md)

LatentFlow implements the model math itself: **training is always our own PyTorch code**. For running (not training)
language and vision language models, `transformers` is available as an optional, isolated inference backend alongside
the native implementation. Install `backend` with the `inference` extra and choose `local_transformers` on the VLM node
or Transformers in the assistant settings. It uses bf16 on CUDA, float32 on CPU, and never enables remote model code.
It does not load arbitrary single-file int8 checkpoints. `diffusers` and `peft` must never be imported
(`backend/tests/test_no_external_model_libraries.py` enforces this). Only utility libraries
are used: `safetensors` (files), `huggingface_hub` (downloads), `tokenizers` (text to ids).

Plato's Key offers native Qwen3/Qwen3-VL encoders through `models/qwen_text/` or optional Transformers
text feature extraction through `vlm/features.py`. Choose Encoder Backend on the Plato's Key node. The latter
requires a supported model exposing hidden states and a fast tokenizer; it aligns text features, not vision towers.
The calibration solver remains native PyTorch, and remote model code is disabled.

## Layout

| Path | Contents |
| :--- | :--- |
| `models/common/lora.py` | `LoRALinear` (LoRA and DoRA), injection by regular expression, ComfyUI key export, reload |
| `models/common/w4a8.py` | Pure-PyTorch `W4A8ConvRotLinear` and cross-platform `PreadSafetensors` streaming reader (single-file > RAM & sharded) |
| `models/magi2/` | MAGI-2 (482B MoE Video+Audio) 40-layer transformer (`dense [0,1,38,39]` + `MoE [2..37]`) and W4A8 streaming weight loader |
| `training/backends/magi2.py` | MAGI-2 W4A8 Video+Audio LoRA training backend (`Wan2.2` 48ch video + `EAR` 64ch audio + `Qwen3.5-27B W4A8` 5120d) |
| `models/common/weights.py` | Builds a module on the meta device and assigns checkpoint tensors; fails on any missing or unexpected key |
| `models/vision/` | DINOv3, DINOv2, SigLIP and LPIPS feature extractors |
| `models/face/` | Face detection, MediaPipe face mesh and blendshapes |
| `models/qwen_image21/` | Qwen-Image 2.1 transformer, RGBA autoencoder, prompt encoding, sampler |
| `models/z_image/` | Z-Image / Z-Image-Turbo 6B single-stream DiT, 16ch FLUX.1 KL VAE, shifted Euler sampler, HF + ComfyUI key converter |
| `training/backends/z_image.py` | Z-Image / Z-Image-Turbo backend (uses `models/qwen_text/` Qwen3-4B layer -2) |
| `models/ideogram4/` | Ideogram 4 (12B) & Ideogram 4.6 dev (9.3B) 34-layer single-stream DiT (MRoPE + AdaLN + 512ch 4×4 ref-latent editing), 128ch latent norm, logit-normal Euler sampler, FP8/INT8 ConvRot loader |
| `training/backends/ideogram4.py` | Ideogram 4 (T2I) & Ideogram 4.6 dev (T2I + Multi-Ref Image Edit) backends (13-layer Qwen3-VL-8B via `models/qwen_text/` + FLUX.2 32ch KL VAE) |
| `models/qwen3_vl/` | Qwen3-VL vision tower, decoder, tokenizer and generation |
| `training/aux_losses/` | Perceptual, frequency and face losses and the Loss Mixer |
| `training/memory/` | Weight quantization and block swapping |
| `models/flux2_native/layers.py` | Rotary positions, RMS / QK norm, attention, modulation, timestep embedding |
| `models/flux2_native/blocks.py` | Double stream and single stream blocks |
| `models/flux2_native/transformer.py` | `Flux2Transformer` and the Klein 4B / 9B configurations |
| `models/flux2_native/autoencoder.py` | 8x VAE, 2x2 patching, fixed latent statistics |
| `models/flux2_native/text_encoder.py` | Qwen3 up to layer 27; concatenates layers 9, 18 and 27 |
| `models/flux2_native/tokenizer.py` | Qwen3 chat template, 512 tokens |
| `models/flux2_native/sampling.py` | Latent tokens, position ids, shifted schedule, Euler with CFG |
| `models/flux2_native/weights.py` | Where each file comes from |
| `models/flux2_native/vae_keys.py` | Tensor name conversion for the autoencoder file |
| `scripts/verify_flux2_parity.py`, `verify_flux2_generate.py`, `verify_flux2_lora.py` | GPU verification against the reference code |
| `training/backends/base.py` | Interface every trainable family implements |
| `training/backends/flux2_klein.py` | FLUX.2 Klein backend |
| `training/trainer.py` | Model independent training loop |

Architecture and checkpoint layout of FLUX.2 follow the reference code published by Black Forest
Labs (<https://github.com/black-forest-labs/flux2>, Apache-2.0).

## Weights (FLUX.2 Klein base 4B)

| Component | Source |
| :--- | :--- |
| Transformer | local `.safetensors`, or `flux-2-klein-base-4b.safetensors` from `black-forest-labs/FLUX.2-klein-base-4B` |
| Autoencoder | `split_files/vae/flux2-vae.safetensors` from `Comfy-Org/flux2-dev` |
| Text encoder and tokenizer | `text_encoder/` and `tokenizer/` from `black-forest-labs/FLUX.2-klein-base-4B` |

## LoRA file format

`diffusion_model.<module>.lora_down.weight`, `.lora_up.weight`, `.alpha` (plus `.dora_scale` for DoRA).

## Verification status (FLUX.2 Klein 4B, NVIDIA A40)

| Check | How | Result |
| :--- | :--- | :--- |
| Sampling schedule equals the reference | `scripts/verify_flux2_parity.py` | Pass (max diff 1e-7) |
| Autoencoder encode / decode equals the reference | same, in float64 | Pass (max diff 7e-14) |
| Transformer output equals the reference | same, in float32 without autocast | Pass (relative error 0) |
| Text to image with native tokenizer, encoder, sampler and VAE | `scripts/verify_flux2_generate.py` | Pass (prompts followed, legible text) |
| Real LoRA training with the native modules | template 17 graph, 121 steps, 5 images | Pass (output moves towards the dataset) |
| Saved LoRA merged by key name into the reference gives our output | `scripts/verify_flux2_lora.py` | Pass (80 layers, relative error 4e-6) |
| DoRA training on the full model | 15 steps, template 17 graph | Pass (80 DoRA layers saved) |
| Edit LoRA with a reference image (guide folder) | 120 steps, 4 pairs, one photo held out | Pass (error to the expected edit 54.7 -> 20.5) |

| FLUX.2 Klein **9B** transformer equals the reference | `verify_flux2_parity.py --architecture FLUX.2-Klein-9B`, float32 | Pass (relative error 1e-5) |
| FLUX.2 Klein 9B text to image and 100 step LoRA training | template 17 graph on 9B | Pass (peak 19 GB, mean loss 0.69 -> 0.56) |

## Other native networks

| Network | Used by | Check | Result |
| :--- | :--- | :--- | :--- |
| DINOv3 ViT-B/16, ViT-L/16 | Perceptual Loss | outputs against a reference implementation | Pass (relative error 6e-7) |
| DINOv2 ViT-L/14, SigLIP SO400M | Perceptual Loss | same | Pass (identical) |
| LPIPS (VGG16) | Perceptual Loss | zero on identical pictures, grows with distortion | Pass (no reference comparison) |
| MediaPipe Face Mesh V2 | Facial loss | against the published TorchScript file | Pass (identical) |
| MediaPipe blendshapes, RetinaFace MobileNet 0.25 | Facial loss | detection and landmarks on a test portrait | Pass (no numerical reference comparison) |
| Qwen3-VL 4B | VLM captioner and curator | tokens, vision features, logits and greedy answer against a reference, float32 | Pass (3e-6; identical answer) |

Frozen weight quantization (fp8, fp8 scaled, int8, nf4) and block swapping were checked by training FLUX.2 4B
with each: peak training VRAM 8.8 GB (bf16), 5.7 GB (fp8 / int8), 4.4 GB (nf4), 2.5 GB (nf4 with every block swapped).
Short runs only; the effect of quantization on final quality was not measured.

Not verified: multiple reference images in one training,
loading the exported file in ComfyUI itself. The Qwen3 text encoder has no direct numerical
comparison; it is checked through image generation and a padding-mask unit test.

Precision note: in float32 the autoencoder differs from the reference by about 1e-3 (rounding in a
long convolution stack); under autocast the reference computes position angles in bfloat16.

## Qwen-Image 2.1

| Check | How (NVIDIA A40) | Result |
| :--- | :--- | :--- |
| Transformer, text to image and with a reference picture | against modelscope/DiffSynth-Studio, float32 | Pass (relative error 6e-6, 8e-7) |
| RGBA autoencoder encode / decode | same, float64 | Matches to float32 rounding (2e-8, 2e-7) |
| Prompt encoding (Qwen3-VL-8B), text only and with a picture | against a reference, float32 | Pass (2e-6, 1.4e-5) |
| Text to image generation | `scripts/verify_qwen_image21_generate.py` | Prompts followed, legible text, peak 16 GB |
| Reference edit generation | two edits of a photograph at cfg 1.0 / 2.5 / 4.0 | Pass: subject preserved, edits applied cleanly |
| LoRA edit training through the studio | template 11, 30 steps on 4 pairs, 512 px | Pass (loss 0.076 -> 0.030, peak 18 GB); effect on outputs not measured |

## MOSS-Image

| Check | How (NVIDIA A40) | Result |
| :--- | :--- | :--- |
| Transformer | against modelscope/DiffSynth-Studio, float32 | Pass (identical) |
| Qwen3.5 hybrid text encoder (Gated DeltaNet) | against a reference implementation, float32 | Pass (9e-7), tokens identical |
| Text to image | 768 px, 30 steps | Prompts followed, legible text, peak 15 GB |
| LoRA training through the studio | template 12, 20 steps, 512 px | Pass (loss 0.753 -> 0.617, peak 11.6 GB); effect on outputs not measured |

## MiniMax-H3-Image

Pruned checkpoints, int8 ConvRot (as published by Comfy-Org) or bfloat16.

| Check | How (NVIDIA A40) | Result |
| :--- | :--- | :--- |
| Int8 ConvRot layer | against comfy-kitchen's dequantisation | Pass (6e-7) |
| Transformer (3 blocks, token refiner, step head, with a reference) and packed sequence | against modelscope/DiffSynth-Studio, float32 | Pass (3e-7, layout identical) |
| Autoencoder, tiled and untiled | same, float64 | Pass (identical; float32 differs by rounding, about 3e-4) |
| Prompt encoder, text only and with a picture (7 of 50 layers) | against a reference, float32 | Pass (2e-7, 2e-6) |
| Text to image and reference edit | six distilled steps on a 2048 px canvas | Prompts followed, edit keeps the subject, peak 23 GB |
| LoRA training through the studio | templates 01, 07, 15 (two references), 8 steps, 512 px | Pass (peak 25 to 29 GB); effect on outputs not measured |

Because the checkpoint is step and guidance distilled, training applies a de-distillation adapter by default
(`ostris/minimax_h3_training_adapter`, image version), as ai-toolkit does; samples are taken without it.

Activations stay in floating point (the reference runtime also quantises them). The checkpoint is
distilled to six noise levels, so training draws its levels from that grid and sampling always uses six steps.

## MiniMax-H3 Video (FL2VA and Ref2VA)

Video and sound are denoised together. Clips are `17 n + 5` frames at 24 fps; the sound track is supervised when the
clip has one. Ref2VA combines ordered references (pictures, videos, sounds) with guide latents anchored on the
timeline of the video (folders named `guide*`, or *Align Video Refs*).

| Check | How (NVIDIA A40) | Result |
| :--- | :--- | :--- |
| Video autoencoder, clip encode, picture encode, decode | against modelscope/DiffSynth-Studio, float32 | Pass (1e-4 to 2e-4) |
| Audio encoder | same | Pass (identical) |
| Transformer and packed sequence, FL2VA and Ref2VA with picture, video and sound references (2 blocks) | same | Pass (4e-7, layouts identical) |
| LoRA training through the studio, FL2VA (template 10) | 6 steps, 512x288, 22 frames | Pass (peak 29 GB) |
| LoRA training through the studio, Ref2VA with three references (template 09) | same | Pass (peak 31 GB) |

Not verified: video sample generation, the prompt encoder on video references against a reference implementation,
and the effect of a trained LoRA. Reference pictures and videos are encoded at a short edge of at most 768 px.

## LTX-2.5

| Check | How (NVIDIA A40) | Result |
| :--- | :--- | :--- |
| Transformer (2 blocks, video and audio) and text connector | against modelscope/DiffSynth-Studio, float32 | Pass (4e-7) |
| Gemma 4 text model (6 layers, local and full attention), tokenizer from the checkpoint | against a reference implementation, float32 | Pass (1e-6) |
| Video and audio encoders, mel filters | same | Pass (identical) |
| LoRA training through the studio | template 05, 6 steps, 512x288, 17 frames | Pass (peak 24 GB) |

Not verified: the exact tokenisation and padding of the released prompt pipeline, and the effect of a trained LoRA.
The video and audio decoders are not implemented, so validation samples are refused.

## Z-Image / Z-Image-Turbo

Pure-PyTorch implementation in `models/z_image/` and `training/backends/z_image.py` (template `34_z_image_turbo_lora.json`):
- **Backbone:** 6B single-stream DiT (`30` main blocks + `2` noise refiners + `2` context refiners, `3840d`, `30` heads, 3D RoPE, SwiGLU FFN, QK-norm).
- **VAE:** 16-channel KL autoencoder (`models/z_image/autoencoder.py`, FLUX.1 16ch layout).
- **Text Encoder:** Qwen3-4B (extracting penultimate hidden state layer `-2`, `2560d`) via `models/qwen_text/`.
- **Checkpoints & LoRA:** Supports Hugging Face sharded weights and ComfyUI single-file `.safetensors` key mapping (`models/z_image/weights.py`); shifted flow-matching Euler sampler (`shift=3.0` for Turbo).

| Check | How | Result |
| :--- | :--- | :--- |
| Architecture forward, 3D RoPE, 16ch KL VAE, ComfyUI key conversion, LoRA backward + sampling | `tests/test_z_image_native.py` (zero `diffusers`) | Pass |

Not verified yet: full-scale 6B LoRA quality run on real weights in ComfyUI.

## Ideogram 4

Pure-PyTorch implementation in `models/ideogram4/` and `training/backends/ideogram4.py` (template `35_ideogram4_lora.json`):
- **Backbone:** 12B 34-layer single-stream DiT (`4096d`, `32` heads, 3D M-RoPE, GQA `qkv`/`o`, SwiGLU `w1`/`w2`/`w3`, AdaLN-Zero + gated residuals).
- **VAE & Latent Norm:** FLUX.2 32-channel KL VAE + 128-channel patchified latent normalization (`models/ideogram4/latent_norm.py`).
- **Text Encoder:** 13-layer Qwen3-VL-8B concatenation (`layers 0, 3, 6, ..., 35 -> 53248d`) via `models/qwen_text/`.
- **Checkpoints & LoRA:** Single-file and sharded `.safetensors` loader with FP8 weight-scale folding (`models/ideogram4/weights.py`); logit-normal rectified-flow sampler.

| Check | How | Result |
| :--- | :--- | :--- |
| Dual-modality forward, 3D M-RoPE, 128ch latent norm, FP8 scale folding, LoRA targets (`qkv`, `o`, `w1`, `w2`, `w3`) + backward | `tests/test_ideogram4_and_dynamic_vram.py` (zero `diffusers`) | Pass |

Not verified yet: full-scale 12B LoRA quality run on real weights.

## Ideogram 4.6 dev

Pure-PyTorch implementation in `models/ideogram4/` (`Ideogram4_6Transformer2DModel`, `Ideogram4_6Files`, `predict_velocity_4_6`, `sample_4_6`) and `training/backends/ideogram4.py` (`Ideogram4_6Backend`), with Edit & T2I templates (`41_ideogram4_6_edit_lora.json`, `42_ideogram4_6_t2i_lora.json`):
- **Backbone:** 9.3B 34-layer single-stream DiT (`4608d`, `18` heads, 3D M-RoPE, AdaLN-Zero + gated residuals) extending Ideogram 4 with **512-channel `4×4×32` reference-image latent conditioning** (`ref_latent_proj`, `reference_latent_indicator`, `INPUT_IMAGE_LATENT_INDICATOR = 5`) on sequence `[text | ref_latents | image]`.
- **VAE & Latent Norm:** FLUX.2 32-channel KL VAE + 128-channel patchified latent normalization (shared with Ideogram 4).
- **Text Encoder:** 13-layer Qwen3-VL-8B concatenation (`layers 0, 3, 6, ..., 35 -> 53248d`) via `models/qwen_text/`.
- **Checkpoints & LoRA:** Dual loader supporting both `ideogram-ai/Ideogram-4.6-dev-Comfy` (single-file `BF16` and `INT8 ConvRot`) and `ideogram-ai/Ideogram-4.6-dev` (sharded Diffusers layout or local folder/file). Gated repos — require accepting the HF license + `HF_TOKEN`.
- **Default Training Adapter (De-distillation):** Automatically loads `ostris/ideogram_4_training_adapter/ideogram46_training_adapter_v1.safetensors` (`204` linear layers across all 34 blocks: `adaln_modulation`, `attention.qkv/o`, `feed_forward.w1/w2/w3`, rank 32, BF16) as a frozen forward-hook `Assistant` during training and disables it during sampling & LoRA export. Set `Distillation / Assistant Adapter` to `none` to disable.
- **Training & Sampling Schedule:** Follows the official `train_lora.sh` recipe: Logit-Normal Flow Matching (`mean=1.0, std=1.0`, `logsnr ∈ [-15, 18]`, `alpha=0.5`), multi-reference editing via `guide_mode="same_name_folder"`, and `qkv`/`o`/`w1`/`w2`/`w3` LoRA targets.

| Check | How | Result |
| :--- | :--- | :--- |
| 512ch 4×4 ref-latent repacking (even & odd grids), MRoPE ref anchors, `[text\|ref\|img]` forward, Logit-Normal sigmas, `Ideogram4_6Backend` Edit + T2I LoRA backward | `tests/test_ideogram4_and_dynamic_vram.py` (zero `diffusers`) | Pass |

Not verified yet: full-scale 9.3B Edit LoRA quality run on real gated weights.

## MAGI-2

Pure-PyTorch streaming LoRA training support for **MAGI-2** (482B MoE audio-video diffusion transformer) quantized to ComfyUI `asym_w4a8_int8` + ConvRot (group size 256), in `models/common/w4a8.py`, `models/magi2/`, and `training/backends/magi2.py`, with ready-to-use workflows **`templates/54_magi2_w4a8_video_lora.json`** and **`templates/55_magi2_w4a8_video_distill.json`** (few-step self-distillation via `base_distillation` + `noise_scheduler` + `rank=32` LoRA):
- **Architecture:** 40 layers (`hidden_size=6144`, `64` Q / `8` KV heads, `mhc_config.num_stream=4`): leading dense layers `[0, 1]`, 36 multi-head MoE layers `[2..37]` (`16` heads × `256` experts, `top_k=8`), and trailing dense layers `[38, 39]`.
- **Latents & Conditioning:** 48-channel `Wan2.2` video VAE (`16×4×`), 64-channel `EAR_VAE` stereo audio, and `5120d` `Qwen3.5-27B` text encoder (`Alissonerdx/MAGI-2-ComfyUI`: `magi2_w4a8_int.safetensors` + `qwen3.5_27b_w4a8_int.safetensors`).
- **Streaming `W4A8` Engine (`models/common/w4a8.py`):** `PreadSafetensors` reads single files larger than host RAM (bypassing Linux `safe_open()` `ENOMEM`) and sharded layouts with cross-platform Windows fallback (`mmap.ACCESS_READ`, locked `seek+read`). `W4A8ConvRotLinear` keeps frozen base weights packed in `int8` and supports standard `LoRALinear` injection + gradient checkpointing with `layer_offload_pinned`.
- **Streaming Quantization Tool (`scripts/quantize_hf_streaming.py`):** Shard-by-shard Hugging Face quantization pipeline used to produce the public `Alissonerdx/MAGI-2-ComfyUI` checkpoints (`sand-ai/MAGI-2` 965.09 GB → `256.09 GiB`, `7.3052%` mean L2 error; `Qwen3.5-27B` 55.56 GB → `17.00 GiB`, `5.9799%` mean L2 error).

| Check | How | Result |
| :--- | :--- | :--- |
| Registry / plugin / file map / `layer_offload_pinned`, template 54 & 55 (distill) validation, W4A8 streaming LoRA train & roundtrip (zero `diffusers`/`peft`/`transformers`) | `tests/test_magi2_lora.py` | Pass (4/4) |
| EntroPack (`E8 + tile-rANS`) sharded + single-file reader, templates 56–58 (`target_modules` verified), real CUDA LoRA forward+backward gradient flow (`torch 2.14.0+cu130` + `entropack 0.1.10`) | `backend/tests/test_entropack_training.py` | Pass (3/3) |

**EntroPack Training (`models/common/entropack.py`):** Sharded or unified single-file `entropack_*` checkpoints (`1.7b`–`3.4b` or mixed-BPP) stream layer-by-layer with lazy `entropack` import (`pip install "numpy>=1.23" "dahuffman>=0.4" "cupy-cuda12x<14"` or `"cupy-cuda13x>=14"`, then `pip install --no-deps entropack`). Templates `56` (style/video `rank=32`), `57` (character `rank=64`), and `58` (few-step distill `rank=32`) set explicit `target_modules` on attention, `split_linear`/`merge_linear`, `shared_gate_up_proj`/`shared_down_proj`, and dense `gate_up_proj`/`down_proj`, keeping routed MoE experts frozen for compact, cross-quant portable LoRAs.

Not verified yet: full-scale 482B MAGI-2 LoRA training quality run on real `256 GiB` W4A8 / `213 GB` EntroPack `3.4b` weights.

## DynamicVRAM (`training/memory/block_swap.py`)

LatentFlow's native memory engine extends CPU block swapping with two DynamicVRAM primitives:
- **Async CUDA-stream prefetch (`BlockSwapper`):** While the GPU executes transformer block `i`, a secondary CUDA stream overlaps H2D PCIe prefetch of block `i+1` and non-blocking D2H offload of completed blocks, cutting CPU-offload step overhead on 8–16 GB GPUs.
- **Layer-by-layer streaming (`stream_module(module, device)`):** Context manager that streams large frozen encoders (e.g. Qwen3-VL-32B, Qwen4-35B, Gemma 4) onto GPU one layer at a time during embedding caching or Plato's Key calibration, keeping peak VRAM around 1–2 GB instead of OOMing.

## Small GPUs (FLUX.2 Klein 4B)

Run on a 46 GB A40 with the process limited to the stated amount (*GPU Memory Limit* on the Trainer Engine), so the
whole run, encoding included, had to fit.

| Template | Limit | Peak while training | Step (A40) |
| :--- | :--- | :--- | :--- |
| 18, fp8, 768 px | 12 GB | 6.4 GB | 1.7 s |
| 19, nf4, 512 px | 8 GB | 4.4 GB | 1.5 s |
| 20, nf4 with every block offloaded, 512 px | 6 GB | 2.5 GB | 1.7 s |

Short runs; the effect of compression on LoRA quality was not measured, and a real small card is slower than an A40.

## Model tools and quantization (FLUX.2 Klein 4B)

| Check | Result |
| :--- | :--- |
| Template 21: convert to int8 ConvRot | 89 matrices converted, 7.2 -> 3.6 GB, mean weight error 0.9% |
| The converted file read by comfy-kitchen | same weights (3e-7) |
| Template 22: extract a known rank 8 change from a tuned copy (Frobenius 0.99, largest rank 32) | rank 8 found in all 4 changed layers, error 0.2% |
| Template 23: merge a LoRA into the model | merged weights equal base + LoRA rounded to bfloat16 |
| Template 24: resize a rank 16 LoRA to rank 8 | completes; the kept share of the norm is reported |
| LoRAs saved by real FLUX.2 trainings | all 80 layer names and input sizes match the checkpoint |

Change of one transformer prediction against bfloat16 (random inputs, so a relative indication, not image quality):
qint8 4.6%, int8 ConvRot 4.6% (5.9% from the converted file, which also compresses more layers), fp8 scaled 9.8%,
fp8 11.4%, nf4 29%.

Not verified: loading the converted, merged or extracted files inside ComfyUI.

## Using models already on this machine

`workspace/local_files.json` maps a repository to local files, so nothing is downloaded twice:

```json
{
  "Qwen/Qwen-Image-2.1": {"transformer": "/models/qwen_image_2.1_int8_convrot.safetensors",
                          "text_encoder": "/models/qwen3vl_8b_int8_convrot.safetensors"},
  "Qwen/Qwen3-VL-32B-Instruct": {"": "/models/qwen3vl_32b_minimax_h3_nvfp4.safetensors"}
}
```

A key naming a file replaces it; a key naming a folder (`""` for the root) replaces its weights, while the
configuration and tokenizer still come from the repository. Quantized layers are expanded when read: the decoding
of nvfp4, scaled fp8 and int8 ConvRot layers matched comfy-kitchen exactly on the tested tensors. A quantized
source gives quantized quality, whatever precision it is expanded to.

## Reinforcement learning (Flow-GRPO)

`training/rl/`: every N steps the model samples a group for one training prompt with a stochastic sampler
(a part of the predicted noise is drawn anew), a vision language model scores each picture, and a clipped
policy gradient plus a KL term towards the frozen base model is added to the LoRA gradients.

| Check | How | Result |
| :--- | :--- | :--- |
| Policy gradient direction, advantages, adapters off for the base model | unit tests | Pass |
| Template 02 through the studio | MiniMax-H3-Image, Qwen3-VL-4B judge, 8 steps, groups of 3 | Runs, rewards parsed, peak 33 GB; improvement of rewards over a long run not measured |

Only GRPO is implemented. At 512 px the rollouts show artifacts (the model's native canvas is 2048 px).

## Adding a model family

1. Create `models/<family>_native/` with one file per component.
2. Implement `training/backends/<model>.py` (`TrainingBackend`).
3. Add it to `FAMILIES` in `training/backends/__init__.py` and set `training_ready=True` in
   `models/plugin_registry.py` only after the verification table for that family passes.


### ComfyUI checkpoint compatibility

The native graph uses the local VAE selected on the upstream VAE Encoder, including routes through a latent cache. Encoder and Decoder node execution also honor local overrides. Use a single compatible safetensors file, a shard directory, or a repository directory with a `vae/` subfolder. The VAE reader accepts unwrapped weights and explicit `first_stage_model.`, `model.first_stage_model.`, `vae.` and `video_vae.` namespaces. Missing parameters and incompatible shapes remain errors.

Qwen-Image 2.1 maps the ComfyUI RGBA VAE names and singleton temporal kernels. Z-Image splits fused QKV while loading. Ideogram uses the shared FP8 reader. Native INT8 loaders recognize quantization metadata and per-layer descriptors. Model family, channel count, text encoder variant and quantization must still match. The filename alone does not establish compatibility.
