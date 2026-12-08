## Model Architect (From-Scratch Modular Model Builder)

LatentFlow includes a pure-PyTorch **Model Architect** node suite (`category: "Model Architect"`) that lets users design, clone, mutate, compile, train from scratch, sample, and export custom neural networks without writing code:

- `arch_clone` (*Clone Existing Architecture*): Clone any of 11 modern reference architectures (FLUX.2 MMDiT, Z-Image DiT, MiniMax-H3 Omni Video+Audio DiT, Wan 2.2 Video DiT, Head-Swap / Edit DiT, Mini Audio 1D DiT, Qwen4 Hybrid Linear+Full MoE LLM, Qwen3 GQA LLM, SDXL UNet, Conv2D VAE) OR infer a blueprint from any local `.safetensors` header with zero VRAM. Supports scale presets (`nano ~5M`, `micro ~25M`, `small ~100M`, `medium ~300M`, `full`).
- `arch_input_stem` (*Architecture Input Stem*): Start from scratch with `image_dit`, `video_dit`, `audio_dit`, `omni_av_dit` (parallel 3D Video + 1D Audio stems like MiniMax-H3), `llm`, `unet`, or `vae`. Set `guide_channels > 0` (e.g. `16`) for **Head Swap / Image Edit / Control** models that take a clean reference/guide latent concatenated with the noisy target.
- `arch_block_stack` (*Architecture Block Stack*): Chainable repeatable stages (`dit_block`, `mmdit_block`, `decoder_block`, `hybrid_block`, `unet_resblock`) with swappable Attention (`mha`, `gqa`, `linear_attn`, `cross_attn`), FFN (`swiglu`, `geglu`, `mlp`, `moe` with top-k experts + shared expert), Norm (`rmsnorm`/`layernorm` + `qk_norm`), and Modulation (`adaln_zero`, `cross_attn`, `none`). Changing `hidden_size` between stacks automatically inserts a learned bridge.
- `arch_output_head` (*Architecture Output Head*): Attaches `unpatchify_2d`, `unpatchify_3d`, `unpatchify_1d`, `lm_head`, or `conv_out_2d` with objective (`flow_matching`, `v_prediction`, `epsilon`, `next_token_ce`, `reconstruction_l1_mse`).
- `arch_compile` (*Compile & Inspect Model*): Instantiates the pure-PyTorch `CompiledArchitecture(nn.Module)`, reports exact parameter counts and VRAM estimate, and supports optional `warm_start_path` from any `.safetensors`.
- `arch_train_scratch` (*Train Model From Scratch*): Trains on connected `dataset`, real `latent` + `conditioning` + `guide` streams, or built-in synthetic batches, with periodic live Euler sample previews (`sample_every`) and standalone export (`model.safetensors`, `config.json`, `model.py`).
- `arch_sample` (*Sample From Scratch Model*): Runs pure-PyTorch Euler ODE sampling (or autoregressive decoding for LLMs) and renders preview PNGs (images, video frame strips, audio spectrograms, or Omni AV strips).
- `arch_export` (*Export Standalone Model*): Saves `model.safetensors`, `config.json`, and a self-contained `model.py`.

### Advising Users on Model Architect
- Always check VRAM fit: on a single 24–32 GB GPU, recommend `micro (~25M)`–`medium (~300M)` for fast from-scratch training, with `grad_checkpointing=True` and `precision='bf16'`.
- Recommend `qk_norm=True` and `norm_type='rmsnorm'` for DiT/MMDiT/LLM stability in bf16.
- For **Head Swap / Image Edit**, recommend `modality='image_dit'`, `in_channels=16`, `guide_channels=16`, `mmdit_block` + `dit_block`, and `objective='flow_matching'`.
- For **Video + Audio (MiniMax-H3 style)**, recommend `modality='omni_av_dit'` with `patch_embed_3d`, `audio_channels=16`, `cross_attn`, and `flow_matching`.
- Remind users they can click the bottom **Architect Live · Visualize / Compare** pill anytime to inspect live parameter counts, tensor shapes, and compare side-by-side against FLUX.2, MiniMax-H3, Z-Image, or Qwen4.
