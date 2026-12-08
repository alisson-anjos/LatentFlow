# Model Architect — Modular From-Scratch Model Builder

LatentFlow **Model Architect** is a 100% pure-PyTorch visual architecture studio (zero `diffusers` or `peft`) for designing, cloning, mutating, compiling, training from scratch, sampling, and exporting custom neural networks directly in the node graph.

## Supported Modalities & Building Blocks

| Modality | Stem | Heads | Objectives | Use Cases |
|---|---|---|---|---|
| `image_dit` | `patch_embed_2d` (+ optional `guide_channels`) | `unpatchify_2d` | `flow_matching`, `v_prediction`, `epsilon` | Mini-FLUX, Mini-Z-Image, **Image Head-Swap / Edit** |
| `video_dit` | `patch_embed_3d` (+ optional `guide_channels`) | `unpatchify_3d` | `flow_matching`, `v_prediction`, `epsilon` | Mini-Wan / 3D Video DiT |
| `omni_av_dit` | Parallel `patch_embed_3d` (Video) + `Conv1d` (Audio) | Dual Video 3D + Audio 1D | Joint Video+Audio `flow_matching` | **MiniMax-H3-style Joint Video + Audio DiT** |
| `audio_dit` | `patch_embed_1d` | `unpatchify_1d` | `flow_matching`, `v_prediction`, `epsilon` | 1D Audio / Speech / Music DiT |
| `llm` | `token_embed` | `lm_head` | `next_token_ce` | Dense GQA LLM (Qwen3) or Hybrid Linear+Full MoE (Qwen4) |
| `unet` / `vae` | `conv_in_2d` | `conv_out_2d` | `epsilon` / `reconstruction_l1_mse` | Residual Conv2D / Latent Upscaler / Autoencoder |

### Modular Block Stacks (`arch_block_stack`)
Chain as many `Architecture Block Stack` nodes as you want (changing `hidden_size` automatically inserts a learned bridge):
- **Block Types:** `dit_block`, `mmdit_block` (Dual-Stream Joint Image+Text), `decoder_block`, `hybrid_block` (alternating O(N) Linear Attention + Full GQA every N layers), `unet_resblock`.
- **Attention:** `mha`, `gqa` (configurable `num_kv_heads`), `linear_attn`, `cross_attn`, `none`.
- **FFN:** `swiglu`, `geglu`, `mlp`, **`moe`** (real Sparse Top-K Mixture-of-Experts with `num_experts`, `top_k`, and optional `shared_expert`).
- **Norm & Modulation:** `rmsnorm` / `layernorm`, `qk_norm`, `adaln_zero` / `cross_attn` / `none`.

## Node Reference

1. **`Clone Existing Architecture` (`arch_clone`)** — Clone any of 11 built-in reference models (*FLUX.2/FLUX.1 MMDiT*, *Z-Image DiT*, *MiniMax-H3 Omni Video+Audio*, *MiniMax-H3 Video*, *Wan 2.2*, *Head-Swap Edit DiT*, *Mini Audio DiT*, *Qwen4 Hybrid MoE*, *Qwen3*, *SDXL UNet*, *Conv2D VAE*) **or** inspect any local `.safetensors` file header (zero VRAM) and scale down (`nano ~5M`, `micro ~25M`, `small ~100M`, `medium ~300M`, `full`).
2. **`Architecture Input Stem` (`arch_input_stem`)** — Start a brand-new architecture from scratch. Set `guide_channels > 0` (e.g. `16`) for Head Swap / Image Edit / Control models.
3. **`Architecture Block Stack` (`arch_block_stack`)** — Append or replace repeatable macro-block stages.
4. **`Architecture Output Head` (`arch_output_head`)** — Attach output projection and training loss objective.
5. **`Compile & Inspect Model` (`arch_compile`)** — Compiles to `CompiledArchitecture(nn.Module)`, calculates exact parameter counts & VRAM budget, and supports optional `warm_start_path` (copies any shape-matching tensors from an existing `.safetensors`).
6. **`Train Model From Scratch` (`arch_train_scratch`)** — Pure-PyTorch AdamW + Cosine LR + bf16 AMP + Gradient Checkpointing trainer. Accepts optional `DATASET`, real `LATENT` + `CONDITIONING` + `GUIDE_BATCH` from LatentFlow's VAE/Text Encoders, or runs on synthetic batches for instant architecture validation. Supports periodic live Euler sample previews (`sample_every`).
7. **`Sample From Scratch Model` (`arch_sample`)** — Runs pure-PyTorch Euler ODE sampling (or autoregressive decoding for LLMs) and renders preview PNGs (images, video frame strips, audio spectrograms, or Omni AV strips).
8. **`Export Standalone Model` (`arch_export`)** — Exports `model.safetensors`, `config.json`, and a self-contained `model.py` loader.

## Live Visualizer & Side-by-Side Comparator

Whenever your canvas contains any `Model Architect` node, a live **`Architect Live · Visualize / Compare`** pill appears at the bottom of the Studio:
- **Live Blueprint:** Updates in real time as you edit parameters or wire blocks — showing exact parameter count, active MoE parameters, Train/Infer VRAM estimate, block diagram, and full tensor shape flow.
- **Side-by-Side Compare:** Compare your canvas architecture side-by-side against any reference model (FLUX.2, MiniMax-H3 Omni AV, Z-Image, Wan 2.2, Qwen4 MoE, etc.) at any scale.

## Ready-to-Run Templates

- `templates/36_model_architect_from_scratch.json` — Mini Image DiT from scratch
- `templates/37_model_architect_clone_mutate.json` — Clone & Train Existing Model (FLUX.2 micro)
- `templates/38_model_architect_mini_video_audio_omni.json` — **Mini Video + Audio Omni DiT (H3-Style)**
- `templates/39_model_architect_mini_audio_dit.json` — **Mini Audio 1D DiT**
