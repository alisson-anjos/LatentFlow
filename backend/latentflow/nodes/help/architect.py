"""Help text and option tooltips for all Model Architect nodes (used by UI tooltips and AI Assistant)."""

from __future__ import annotations

HELP: dict[str, dict[str, dict]] = {
    "arch_clone": {
        "params": {
            "source_mode": "Choose a built-in modern architecture preset or inspect any local .safetensors checkpoint header (zero VRAM).",
            "preset": "Reference model family to clone into an editable Architecture Blueprint.",
            "safetensors_path": "Path to any .safetensors file; LatentFlow inspects tensor shapes in the header without loading weights to VRAM.",
            "scale": "Scale width and depth down so you can train from scratch on a single GPU (nano ~5M, micro ~25M, small ~100M, medium ~300M, or full).",
            "name": "Optional custom name for the cloned architecture and exported files.",
        },
        "options": {
            "scale": {
                "full": "Exact original layer count and hidden width of the reference architecture.",
                "medium (~300M)": "Balanced ~300M-class scale ideal for serious single-GPU RTX 5090 / 4090 from-scratch runs.",
                "small (~100M)": "Fast ~100M-class scale great for domain-specific models (e.g., Head Swap, style micro-DiT).",
                "micro (~25M)": "Very fast ~25M scale for rapid architecture experiments and ablations.",
                "nano (~5M)": "Tiny ~5M scale for instant sanity checks and CPU/low-VRAM prototyping.",
            },
        },
    },
    "arch_input_stem": {
        "params": {
            "name": "Name of your custom model (saved in config.json and model.safetensors metadata).",
            "modality": "Core model type: Image DiT, Video 3D DiT, Audio 1D DiT, Omni Audio+Video DiT (H3-style), Causal LLM, UNet 2D, or Conv2D VAE.",
            "stem_type": "How raw/latent inputs are converted into hidden representations.",
            "hidden_size": "Primary transformer/feature channel width (multiple of 64 recommended).",
            "in_channels": "Target latent/image channel count (e.g. 16 for FLUX/Wan latents, 24 for H3, 3 for raw RGB).",
            "guide_channels": "Extra clean conditioning channels concatenated at input (set to 16 for Head Swap / Image Edit models).",
            "cond_dim": "Dimension of text/semantic conditioning tokens (0 for unconditional models).",
            "pos_encoding": "Positional encoding strategy injected into attention layers.",
        },
        "options": {
            "pos_encoding": {
                "rope_2d": "True 2D Axial RoPE (separate H and W axes). Best for all 2D image DiT / MMDiT models; generalizes across resolutions (256->512->1024).",
                "rope_3d": "True 3D Spatio-Temporal RoPE (T, H, W axes). Best for Video DiT and Omni Video+Audio models.",
                "rope_1d": "1D Rotary Position Embedding. Best for LLMs and 1D Audio DiT sequences.",
                "sinusoidal": "Fixed sinusoidal positions. Simple fallback for small experiments.",
                "learned": "Learned positional table. Fixed resolution only.",
                "none": "No positional encoding (use for pure Conv2D UNet / VAE).",
            },
            "stem_type": {
                "patch_embed_2d": "Conv2D patchify for 2D images or VAE latents (FLUX, Z-Image, DiT).",
                "patch_embed_3d": "Conv3D spatio-temporal patchify for video latents (Wan 2.2, MiniMax-H3).",
                "patch_embed_1d": "Conv1D temporal patchify for 1D audio latents.",
                "token_embed": "Vocabulary lookup table for causal LLMs (Qwen3, Qwen4).",
                "conv_in_2d": "3x3 Conv2D input layer for UNet and Conv2D VAE/Upscalers.",
            },
            "modality": {
                "image_dit": "2D latent Diffusion / Flow-Matching Transformer (FLUX / Z-Image / DiT style).",
                "video_dit": "3D spatio-temporal Video Diffusion Transformer (Wan 2.2 / H3 Video style).",
                "audio_dit": "1D sequence Audio Flow-Matching Transformer for speech/music latents.",
                "omni_av_dit": "Joint 3D Video + 1D Audio Omni Transformer (MiniMax-H3 style) with shared attention across both modalities.",
                "llm": "Causal autoregressive Transformer decoder (Qwen3 / Qwen4 MoE / Llama style).",
                "unet": "2D Residual Conv2D backbone with timestep conditioning.",
                "vae": "2D Convolutional Autoencoder / Latent Upscaler trained with L1+MSE reconstruction.",
            },
        },
    },
    "arch_block_stack": {
        "params": {
            "stack_mode": "Append adds a new stage after previous stacks (e.g., MMDiT -> Single-Stream); replace_all swaps out cloned stacks.",
            "block_type": "Macro-block architecture repeated N times in this stage.",
            "num_layers": "Number of repeated blocks in this stage.",
            "hidden_size": "Stage hidden width; leave 0 to inherit automatically (changing width inserts a learned projection bridge).",
            "attention_type": "Attention kernel used inside each block.",
            "ffn_type": "Feed-forward network variant; 'moe' enables real Sparse Top-K Mixture-of-Experts.",
            "qk_norm": "Applies RMSNorm/LayerNorm to Q and K before attention; strongly recommended to prevent bf16 loss spikes.",
            "modulation": "How timestep/conditioning modulates each block (AdaLN-Zero is standard for DiT/Flow Matching).",
        },
        "options": {
            "block_type": {
                "dit_block": "Standard single-stream DiT block with AdaLN-Zero and optional cross-attention.",
                "mmdit_block": "Dual-stream joint Image+Text attention block (FLUX / SD3 style).",
                "decoder_block": "Causal pre-norm Transformer block for autoregressive LLMs.",
                "hybrid_block": "Alternates fast O(N) Linear Attention with Full GQA Attention every N layers (Qwen4 style).",
                "unet_resblock": "Residual Conv2D + GroupNorm + timestep modulation block.",
            },
            "attention_type": {
                "mha": "Multi-Head Attention (PyTorch SDPA). Full capacity; best default for Image/Video DiT.",
                "gqa": "Grouped-Query Attention (fewer KV heads). Cuts KV-cache VRAM 4-8x; standard in Qwen3/Qwen4/Llama LLMs.",
                "linear_attn": "Gated O(N) Linear Attention. Scales linearly to very long sequences; used in Qwen4 hybrid layers.",
                "cross_attn": "Self-Attention + dedicated Text/Reference Cross-Attention. Great when conditioning on external embeddings or reference images.",
                "none": "No attention (pure convolutional / MLP stage).",
            },
            "norm_type": {
                "rmsnorm": "Root-Mean-Square Norm (faster, no mean-centering). Modern standard in FLUX, Z-Image, Qwen, Llama.",
                "layernorm": "Classic LayerNorm (mean + variance centering).",
            },
            "modulation": {
                "adaln_zero": "Adaptive LayerNorm with zero-initialized gates from timestep. Essential for stable from-scratch DiT/Flow-Matching training.",
                "cross_attn": "Injects conditioning via Cross-Attention without AdaLN.",
                "none": "No timestep modulation (use for LLMs, VAEs, or plain blocks).",
            },
            "ffn_type": {
                "swiglu": "SiLU-gated MLP (standard in FLUX, Z-Image, Qwen, Llama).",
                "geglu": "GELU-gated MLP (used in Wan and Gemma).",
                "mlp": "Classic 2-layer GELU MLP.",
                "moe": "Sparse Top-K Mixture-of-Experts with router + optional always-active shared expert.",
            },
        },
    },
    "arch_output_head": {
        "params": {
            "head_type": "Final projection mapping hidden states back to image/video/audio latents or vocabulary logits.",
            "objective": "Training loss objective paired with this head.",
        },
        "options": {
            "objective": {
                "flow_matching": "Rectified Flow velocity prediction (noise - x0); best default for modern image/video/audio DiTs.",
                "v_prediction": "Cosine v-prediction diffusion objective.",
                "epsilon": "Classic DDPM noise prediction objective.",
                "next_token_ce": "Autoregressive next-token cross-entropy loss for LLMs.",
                "reconstruction_l1_mse": "L1 + MSE reconstruction loss for VAEs and latent upscalers.",
            },
        },
    },
    "arch_compile": {
        "params": {
            "warm_start_path": "Optional .safetensors checkpoint to copy any shape-matching tensors from before training.",
        },
    },
    "arch_train_scratch": {
        "params": {
            "steps": "Total optimizer steps to run from scratch.",
            "batch_size": "Samples per step.",
            "lr": "Peak AdamW learning rate (cosine decay with warmup).",
            "precision": "Training precision (bf16 recommended on RTX 30/40/50 series).",
            "grad_checkpointing": "Recomputes block activations during backward to cut VRAM by ~60%.",
            "ema_decay": "Exponential Moving Average decay for weights (0.995 recommended; produces much sharper samples from scratch, 0 disables EMA).",
            "cond_dropout": "Probability of dropping conditioning/guide during training to enable Classifier-Free Guidance (0.10 recommended).",
            "cfg_scale": "Classifier-Free Guidance scale during sampling (3.0-5.0 gives sharper details and stronger adherence; 1.0 disables CFG).",
            "log_every": "Write a training loss line to the Console every N steps (set to 1 for every step, 10-25 for long runs).",
            "save_every": "Save intermediate EMA checkpoints every N steps during long runs (0 saves only at the end).",
            "sample_every": "Generate a live Euler sample preview PNG every N steps (auto-decodes to crisp RGB when a FLUX.1 VAE is connected).",
            "sample_steps": "Number of Euler ODE steps used for each preview sample.",
            "output_dir": "Folder where model.safetensors, config.json, model.py, and sample previews are saved.",
        },
    },
    "arch_sample": {
        "params": {
            "steps": "Number of Euler ODE denoising steps (or autoregressive tokens for LLMs).",
            "seed": "Random seed for reproducible sampling.",
            "output_path": "Where to save the rendered preview PNG.",
        },
    },
    "arch_export": {
        "params": {
            "output_dir": "Destination folder for model.safetensors, config.json, and standalone model.py.",
            "dtype": "Weight storage precision in model.safetensors.",
        },
    },
}


# World models (agent JEPA) and settings that had no explanation yet; merged into HELP choice by choice.
ADDITIONS: dict[str, dict[str, dict]] = {
    "arch_input_stem": {
        "params": {
            "patch_size": "Spatial patch size of the 2D/3D patch embedding: each patch of this many pixels or latent cells becomes one token.",
            "temporal_patch_size": "Frames merged into one token by the 3D patch embedding (video models).",
            "audio_channels": "Channels of the audio latent for Audio and Omni AV models.",
            "audio_patch_size": "Audio latent steps merged into one token.",
            "sample_audio_len": "Audio latent length used for synthetic batches, the parameter count and previews.",
            "vocab_size": "Token vocabulary size of an LLM's embedding table.",
            "sample_height": "Latent height used for synthetic batches, shape tracing and previews.",
            "sample_width": "Latent width used for synthetic batches, shape tracing and previews.",
            "sample_frames": "Latent frames used for synthetic batches, shape tracing and previews (video models).",
            "memory_units": "Kenyon-like units of the plastic memory: more units remember more distinct situations.",
            "frozen": "Keep this part's weights fixed while the rest trains (model surgery).",
        },
        "options": {
            "modality": {
                "world_model": "Agent brain trained on recorded episodes: sensors -> latent (JEPA with SIGReg), a causal predictor "
                               "for what happens next, a movement policy, extra taught heads and an optional plastic memory.",
            },
            "stem_type": {
                "sensor_embed": "Named sensor vectors per step (vision rays, smell, sound, touch, body sense): each is cut into "
                                "patches and embedded as tokens. Used by world models.",
            },
        },
    },
    "arch_output_head": {
        "params": {
            "out_channels": "Channels predicted by the output head (usually the input latent channels).",
            "audio_channels": "Channels of the audio output head (Omni AV models).",
            "patch_size": "Spatial patch size undone by the unpatchify head; match the input stem.",
            "temporal_patch_size": "Temporal patch size undone by the 3D unpatchify head; match the input stem.",
            "audio_patch_size": "Audio patch size undone by the 1D/audio head; match the input stem.",
            "vocab_size": "Vocabulary size of the LM head; match the input stem.",
            "policy_head": "Add a movement head that learns the imitation target (or the action taken) from the belief.",
            "frozen": "Keep the head's weights fixed while the rest trains.",
        },
        "options": {
            "head_type": {
                "unpatchify_2d": "Linear projection back to 2D patches of the image/latent grid.",
                "unpatchify_3d": "Linear projection back to spatio-temporal patches of a video latent.",
                "unpatchify_1d": "Linear projection back to 1D audio latent patches.",
                "lm_head": "Projection to vocabulary logits for next-token prediction.",
                "conv_out_2d": "3x3 Conv2D output layer for UNets, VAEs and upscalers.",
                "latent_predictor": "World model heads: future latents (dynamics), movement (policy) and any extra taught targets.",
            },
            "objective": {
                "jepa_sigreg": "Joint-embedding prediction of the next latents plus SIGReg, which keeps the latent an isotropic "
                               "Gaussian so it cannot collapse (LeJEPA / LeWorldModel). World models only.",
            },
        },
    },
    "arch_train_scratch": {
        "params": {
            "weight_decay": "Decoupled weight decay of the optimizer.",
            "num_gpus": "GPUs to use with a multi-GPU strategy.",
            "keep_last_checkpoints": "How many scheduled checkpoints to keep (0 keeps all).",
            "save_optimizer_state": "Also save optimizer and EMA state for an exact resume (larger files).",
            "resume_from": "A training-state file saved earlier, to continue from it.",
            "wm_w_prediction": "World models only: weight of the latent prediction loss.",
            "wm_w_policy": "World models only: weight of the movement (imitation) loss.",
            "wm_w_heads": "World models only: weight of the extra taught heads.",
        },
        "options": {
            "optimizer_type": {
                "AdamW": "Standard AdamW, the safe default.",
                "AdamW8bit": "AdamW with 8-bit states: less VRAM, nearly the same result.",
                "Muon": "Orthogonalised (Newton-Schulz) updates for matrices; often faster from scratch.",
                "CAME": "Confidence-guided factorised optimizer, about half the optimizer memory.",
                "Lion8bit": "Sign-based Lion with 8-bit state; use a smaller learning rate.",
                "Adafactor": "Factorised second moments, very low memory.",
                "Prodigy": "Learning-rate-free adaptive optimizer (set lr to 1).",
                "Automagic2": "LatentFlow's per-parameter adaptive learning-rate optimizer, version 2.",
                "Automagic3": "LatentFlow's per-parameter adaptive learning-rate optimizer, version 3.",
                "Automagic4": "LatentFlow's per-parameter adaptive learning-rate optimizer, version 4.",
            },
            "distributed_strategy": {
                "single": "One GPU.",
                "block_parallel": "Split the blocks across GPUs to fit a larger model.",
                "data_parallel": "Run batches on several GPUs at once.",
            },
            "precision": {
                "bf16": "bfloat16 mixed precision: fast and stable on modern GPUs.",
                "fp16": "float16 mixed precision for GPUs without bfloat16.",
                "fp32": "Full precision: slowest, for debugging.",
            },
        },
    },
}

for _node, _entry in ADDITIONS.items():
    _slot = HELP.setdefault(_node, {"params": {}, "options": {}})
    _slot.setdefault("params", {}).update(_entry.get("params", {}))
    for _name, _choices in _entry.get("options", {}).items():
        _slot.setdefault("options", {}).setdefault(_name, {}).update(_choices)
