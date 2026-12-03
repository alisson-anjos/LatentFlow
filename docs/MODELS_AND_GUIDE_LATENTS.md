# Supported Models, Tensor Contracts, ConvRot8 & Guide Latents

> **Read first.** The tensor contracts below describe the models the editor knows about. Only the families listed as
> trainable in [NATIVE_MODELS.md](./NATIVE_MODELS.md) can train. The MiniMax-H3 engine described in section 3 is old
> scaffolding that does not use real weights; it is disabled and will be replaced.

## 1. Canonical Model Tensor Contracts (`backend/latentflow/core/arch_specs.py`)
`GraphCompiler.validate()` automatically checks cross-node tensor compatibility across `VAE Encoder → DiT`, `VAE Encoder → VAE Decoder`, `DiT → VAE Decoder`, and `Text Encoder → DiT`:

| Model Backbone | Params / Layers | Latent VAE | Text Encoder | Max Control Refs | Special Features |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **MiniMax-H3-Image** | 33B DiT · 50L · 5376d · 3D RoPE | 24ch · 16× (CNN Enc + 24L ViT Dec) | Qwen3-VL L50 (5376d / 5120d proj) | 12 | Int8-ConvRot256, Guide Latents, `control_latent_only`, `h3_source_phase_v1` |
| **MiniMax-H3-Video Ref2VA** | 33B Omni Video+Audio · 50L | 24ch · 16×4× 3D VAE + Stereo Audio | Qwen3-VL L50 | 12 | Packed ref sequence, `align_video_refs` (IC-LoRA RoPE), `control_latent_only` |
| **MiniMax-H3-Video FL2VA** | 33B First/Last Video+Audio · 50L | 24ch · 16×4× 3D VAE + Stereo Audio | Qwen3-VL L50 | 2 | Hard start/end spatial anchor frames (`first_only`, `first_and_last`, `last_only`) |
| **FLUX.2-Klein-9B** | 9B DiT · 8 Double + 24 Single · 4096d | 32ch · 8× (`AutoencoderKLFlux2`) | Qwen3-8B (Layers 9, 18, 27) | 4 | Base + Multi-Control Edit |
| **FLUX.2-Klein-4B** | 4B DiT · 5 Double + 20 Single · 3072d | 32ch · 8× (`AutoencoderKLFlux2`) | Qwen3-4B (Layers 9, 18, 27) | 4 | Fast Base + Multi-Control Edit |
| **Qwen-Image-2.1** | 7B Single-Stream · 32L · Block-Causal | 64ch · 16× RGBA (Native Alpha) | Qwen3-VL-8B (36L · 4096d) | 10 | Prefix KV cache, native RGBA alpha channel |
| **MOSS-Image** | 5.1B Single-Stream · 42L · Flow Match | 32ch · 8× (FLUX.2 VAE) | Qwen3.5-9B Hybrid (Gated-DeltaNet) | 4 | Long-form multilingual typography & JSON layouts |

## 2. Bridging Incompatible Models: `Tensor Adapter / Projection`
When a user wires incompatible architectures (e.g., `FLUX.2 32ch VAE → MiniMax-H3-Image 24ch` or `Qwen3.5-9B → MiniMax-H3-32B`), inserting a **`Tensor Adapter / Projection`** node (`type="tensor_adapter"`) bridges the tensor shape using `conv1x1_proj`, `mlp_connector`, `perceiver_resampler`, `spatial_pixel_unshuffle`, or `pad_or_slice`. When `trainable=True`, its weights are optimized jointly with LoRA/DiT.

## 3. Native MiniMax-H3-Image Engine (`backend/latentflow/models/h3_native/`)
- **`convrot.py` (W8A8 Int8-ConvRot256)**:
  - Uses Kronecker-powered 4×4 Regular Hadamard matrix `R_256` (symmetric & orthonormal: `R = R^T = R^-1`).
  - Forward uses hardware Int8 Tensor Core GEMM (`torch._int_mm`) with per-token dynamic activation quantization and per-row `weight_scale`.
  - Backward computes `grad_x` with on-the-fly dequantization so frozen 33B weights remain `int8` (~20 GB total).
  - Trainable LoRA weights (`lora_down`, `lora_up`) are attached in the **unrotated** input basis so exported `.safetensors` load directly in ComfyUI (`diffusion_model.blocks.{i}.{attn,mlp}.{proj}.lora_{down,up}.weight` + `.alpha`).
- **`guide_rope.py` (Guide Latents & Reference RoPE)**:
  - `guide_rope_layout="overlap"`: places guide/control tokens on the exact `(h, w)` grid of the target (`t=0` clean, target at `t=1` noisy) for pixel-aligned IC-LoRA / Edit training.
  - `guide_rope_layout="sidecar"`: shifts guide tokens to the right of `target.w.max() + step + margin`, vertically centered.
  - `reference_source_phase=True` (`h3_source_phase_v1`): adds `phase_scale * theta**(-d / half_dim)` to guide token rotary angles while keeping target/text tokens (`source_value = 0`) bit-identical.
  - `guide_keep_aspect=True`: preserves guide aspect ratio on the `/32` VAE+patch grid (`keep_aspect_guide_size`).
- **`latent_cache.py`**: Pre-encodes and caches target + control latents and text embeddings to `workspace/cache/h3_latents/*.safetensors` before loading the 33B DiT.


---

## Fast Live $x_0^{\text{pred}}$ Preview Decoding (Tiny AutoEncoders)
To preview predicted $x_0^{\text{pred}} = \text{noisy} + (1 - t) \cdot v_{\text{pred}}$ during training without loading the full multi-GB VAE alongside the 33B DiT, LatentFlow supports lightweight **Tiny AutoEncoders** configured on `TrainerEngineNode` (`decode_step_preview=True` + `preview_decoder`):
- **MiniMax-H3-Image:** `Kijai/MiniMax-H3-TAE` → `vae_approx/taeh3_image.safetensors`
- **MiniMax-H3-Video (Ref2VA / FL2VA):** `Kijai/MiniMax-H3-TAE` → `vae_approx/taeh3.safetensors`
- **Overhead:** `<30 MB` VRAM and `~2–5 ms` per preview (disabled by default for zero overhead).
