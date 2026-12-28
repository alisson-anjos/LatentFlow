from __future__ import annotations

from typing import Any

# Canonical architecture metadata for VAE, Text Encoder, DiT Backbone, and Perceptual Vision models.
# Grounded in real 2026 model architectures:
# - MiniMax-H3-Image (33B DiT, 50L, 5376d, 24ch (text 5120d) 16x CNN/ViT VAE, Qwen3-VL L50)
# - MiniMax-H3-Video (Ref2VA / FL2VA, 33B Omni DiT, 50L, 24ch 3D VAE + Audio, Qwen3-VL L50, up to 12 refs)
# - FLUX.2-Klein-9B & 4B (9B/4B DiT, 32ch AutoencoderKLFlux2, Qwen3-8B/4B multi-layer)
# - Qwen-Image-2.1 (7B single-stream DiT, 32L, 64ch 16x RGBA VAE, Qwen3-VL-8B, up to 10 refs)
# - MOSS-Image (5.1B single-stream DiT, 42L, FLUX.2 32ch VAE, Qwen3.5-9B Gated-DeltaNet)

VAE_SPECS: dict[str, dict[str, Any]] = {
    "MiniMax-H3 Image VAE (24ch 16x CNN/ViT)": {
        "family": "MiniMax-H3",
        "latent_channels": 24,
        "spatial_compression": "16×",
        "temporal_compression": "1× (Image)",
        "layers": "Hybrid CNN Enc + 24L 2D ViT Dec",
        "output_shape": "[B, 24, H/16, W/16]",
        "compatible_with": ["MiniMax-H3-Image"],
    },
    "MiniMax-H3 Video 3D VAE (24ch 16x4x + Audio)": {
        "family": "MiniMax-H3-Video",
        "latent_channels": 24,
        "spatial_compression": "16×",
        "temporal_compression": "4× (Video + Stereo Audio)",
        "layers": "3D Causal CNN Enc + ViT Video/Audio Dec",
        "output_shape": "[B, 24, T/4, H/16, W/16]",
        "compatible_with": ["MiniMax-H3-Video-Ref2VA", "MiniMax-H3-Video-FL2VA"],
    },
    "FLUX.2 32ch VAE (32ch 8x Patch-128)": {
        "family": "FLUX.2",
        "latent_channels": 32,
        "spatial_compression": "8× (16× patchified)",
        "temporal_compression": "1× (Image)",
        "layers": "AutoencoderKLFlux2 (4 down / 4 up)",
        "output_shape": "[B, 32, H/8, W/8]",
        "compatible_with": ["MOSS-Image", "FLUX.2-Klein-9B", "FLUX.2-Klein-4B", "Ideogram-4", "Ideogram-4.6"],
    },
    "Qwen-Image-2.1 RGBA VAE (64ch 16x Alpha)": {
        "family": "Qwen-Image-2.1",
        "latent_channels": 64,
        "spatial_compression": "16×",
        "temporal_compression": "1× (RGBA Native Alpha)",
        "layers": "64ch 16× RGBA Autoencoder",
        "output_shape": "[B, 64, H/16, W/16]",
        "compatible_with": ["Qwen-Image-2.1"],
    },
    "FLUX.1 16ch VAE (16ch 8x KL)": {
        "family": "FLUX.1",
        "latent_channels": 16,
        "spatial_compression": "8×",
        "temporal_compression": "1× (Image)",
        "layers": "KL-Autoencoder (4 down / 4 up)",
        "output_shape": "[B, 16, H/8, W/8]",
        "compatible_with": ["FLUX.1-dev", "FLUX.1-schnell", "Z-Image-Turbo", "Z-Image"],
    },
    "LTX-2.5 Video VAE (128ch 32x8x)": {
        "family": "LTX-2.5",
        "latent_channels": 128,
        "spatial_compression": "32×",
        "temporal_compression": "8× (Video)",
        "layers": "3D video VAE (separate audio VAE)",
        "output_shape": "[B, 128, (F-1)/8+1, H/32, W/32]",
        "compatible_with": ["LTX-2.5"],
    },
    "MAGI-2 Video VAE (48ch 16x4x Wan2.2 + EAR Audio)": {
        "family": "MAGI-2",
        "latent_channels": 48,
        "spatial_compression": "16×",
        "temporal_compression": "4× (Video + 44.1 kHz Stereo Audio)",
        "layers": "Wan2.2 48ch encoder + TurboVAED decoder + EAR_VAE audio",
        "output_shape": "[B, 48, (F-1)/4+1, H/16, W/16]",
        "compatible_with": ["MAGI-2"],
    },
    "Wan 3D Causal VAE (16ch 8x4x Video)": {
        "family": "Wan",
        "latent_channels": 16,
        "spatial_compression": "8×",
        "temporal_compression": "4× (Video)",
        "layers": "3D Causal Conv (4 stages)",
        "output_shape": "[B, 16, (F-1)/4+1, H/8, W/8]",
        "compatible_with": ["Wan2.1", "Wan2.2"],
    },
    "SDXL 4ch VAE (4ch 8x KL-f8)": {
        "family": "SDXL",
        "latent_channels": 4,
        "spatial_compression": "8×",
        "temporal_compression": "1× (Image)",
        "layers": "KL-f8 ResNet (4 down / 4 up)",
        "output_shape": "[B, 4, H/8, W/8]",
        "compatible_with": ["SDXL", "SD1.5"],
    },
}

VAE_ALIASES: dict[str, str] = {
    "FLUX.2 16ch VAE": "FLUX.2 32ch VAE (32ch 8x Patch-128)",
    "Flux 16ch VAE": "FLUX.1 16ch VAE (16ch 8x KL)",
    "Wan 3D Causal VAE": "Wan 3D Causal VAE (16ch 8x4x Video)",
    "SDXL 4ch VAE": "SDXL 4ch VAE (4ch 8x KL-f8)",
}

TEXT_ENCODER_SPECS: dict[str, dict[str, Any]] = {
    "Qwen3-VL (Layer 50 · 5120d · MiniMax-H3)": {
        "family": "MiniMax-H3",
        "hidden_dim": 5120,
        "layers": "Qwen3-VL (extract Layer 50, supports VLM ref images)",
        "max_tokens": 512,
        "supports_vision_refs": True,
        "output_shape": "[B, seq, 5120]",
        "compatible_with": ["MiniMax-H3-Image", "MiniMax-H3-Video-Ref2VA", "MiniMax-H3-Video-FL2VA"],
    },
    "Qwen3-VL-8B (13-Layer · 53248d · Ideogram-4)": {
        "family": "Ideogram-4",
        "hidden_dim": 4096,
        "layers": "13 Qwen3-VL-8B Layers (0,3,6,...,35 concat -> 53248d)",
        "max_tokens": 512,
        "supports_vision_refs": False,
        "output_shape": "[B, seq, 53248]",
        "compatible_with": ["Ideogram-4", "Ideogram-4.6"],
    },
    "Qwen3-VL-8B (36L · 4096d · Qwen-Image-2.1)": {
        "family": "Qwen-Image-2.1",
        "hidden_dim": 4096,
        "layers": "36 VLM Layers (Text + up to 10 control images)",
        "max_tokens": 1024,
        "supports_vision_refs": True,
        "output_shape": "[B, seq, 4096]",
        "compatible_with": ["Qwen-Image-2.1"],
    },
    "Qwen3.5-9B Hybrid (Gated-DeltaNet · 4096d · MOSS-Image)": {
        "family": "MOSS-Image",
        "hidden_dim": 4096,
        "layers": "Qwen3.5-9B Gated-DeltaNet Hybrid (JSON layout + long text)",
        "max_tokens": 1024,
        "supports_vision_refs": False,
        "output_shape": "[B, seq, 4096]",
        "compatible_with": ["MOSS-Image"],
    },
    "Qwen3-4B (Layer -2 · 2560d · Z-Image)": {
        "family": "Z-Image",
        "hidden_dim": 2560,
        "layers": "36L Qwen3-4B (extract Layer -2)",
        "max_tokens": 512,
        "supports_vision_refs": False,
        "output_shape": "[B, seq, 2560]",
        "compatible_with": ["Z-Image-Turbo", "Z-Image"],
    },
    "Qwen3-8B / 4B (Multi-Layer · 4096d · FLUX.2)": {
        "family": "FLUX.2",
        "hidden_dim": 4096,
        "layers": "Layers 9, 18, 27 concat",
        "max_tokens": 512,
        "supports_vision_refs": False,
        "output_shape": "[B, seq, 12288] (3×4096)",
        "compatible_with": ["FLUX.2-Klein-9B", "FLUX.2-Klein-4B"],
    },
    "Dual CLIP-L + T5-XXL (768d+4096d · FLUX.1)": {
        "family": "FLUX.1",
        "hidden_dim": 4096,
        "layers": "CLIP-L (12L) + T5-XXL (24L)",
        "max_tokens": 512,
        "supports_vision_refs": False,
        "output_shape": "[B, 512, 4096] + [B, 768]",
        "compatible_with": ["FLUX.1-dev", "FLUX.1-schnell", "Z-Image-Turbo", "Z-Image"],
    },
    "Gemma 4 12B + projection (4096d · LTX-2.5)": {
        "family": "LTX-2.5",
        "hidden_dim": 4096,
        "layers": "Gemma 4 12B with the LTX-2.5 projection",
        "max_tokens": 1024,
        "supports_vision_refs": False,
        "output_shape": "[B, seq, 4096] video + audio context",
        "compatible_with": ["LTX-2.5"],
    },
    "Qwen3.5-27B (Layer 61 · 5120d · MAGI-2 W4A8)": {
        "family": "MAGI-2",
        "hidden_dim": 5120,
        "layers": "64L Qwen3.5-27B (extract Layer 61, 0.90 GiB VRAM W4A8 streaming)",
        "max_tokens": 16384,
        "supports_vision_refs": True,
        "output_shape": "[B, seq, 5120]",
        "compatible_with": ["MAGI-2"],
    },
    "UMT5-XXL (24L · 4096d · Wan)": {
        "family": "Wan",
        "hidden_dim": 4096,
        "layers": "24 Multilingual T5 Layers",
        "max_tokens": 512,
        "supports_vision_refs": False,
        "output_shape": "[B, 512, 4096]",
        "compatible_with": ["Wan2.1", "Wan2.2"],
    },
    "Molmo-3 4B (Layer 28 · 2560d · VLM)": {
        "family": "Molmo-3",
        "hidden_dim": 2560,
        "layers": "36L Qwen3-4B + SigLIP 2 (extract Layer 28)",
        "max_tokens": 512,
        "supports_vision_refs": True,
        "output_shape": "[B, seq, 2560]",
        "compatible_with": ["SAM 3.1 Multiplex", "Z-Image"],
    },
    "SAM 3.1 Multiplex (Layer 25 · 256d Resizer)": {
        "family": "SAM 3.1",
        "hidden_dim": 256,
        "layers": "24L OpenCLIP + Linear Resizer (1024d → 256d)",
        "max_tokens": 32,
        "supports_vision_refs": False,
        "output_shape": "[B, 32, 256]",
        "compatible_with": ["SAM 3.1 Multiplex"],
    },
}

TEXT_ENCODER_ALIASES: dict[str, str] = {
    "Qwen3-VL (Layer 50 · 5376d · MiniMax-H3)": "Qwen3-VL (Layer 50 · 5120d · MiniMax-H3)",
    "Qwen3-VL (Layer 50 - MiniMax-H3)": "Qwen3-VL (Layer 50 · 5120d · MiniMax-H3)",
    "Qwen3-VL (MiniMax-H3, Layer 50)": "Qwen3-VL (Layer 50 · 5120d · MiniMax-H3)",
    "Qwen3-8B / 4B (FLUX.2 Klein)": "Qwen3-8B / 4B (Multi-Layer · 4096d · FLUX.2)",
    "Dual CLIP-L + T5-XXL": "Dual CLIP-L + T5-XXL (768d+4096d · FLUX.1)",
    "CLIP-L + T5-XXL": "Dual CLIP-L + T5-XXL (768d+4096d · FLUX.1)",
    "UMT5-XXL (Wan)": "UMT5-XXL (24L · 4096d · Wan)",
}

DIT_SPECS: dict[str, dict[str, Any]] = {
    "MiniMax-H3-Image": {
        "family": "MiniMax-H3",
        "params": "33B DiT",
        "layers": "50 Transformer Blocks",
        "hidden_dim": 5376,
        "patch_size": "2×2 (32px/token)",
        "rope": "3D RoPE",
        "max_control_images": 12,
        "supports_control_latent_only": True,
        "expected_vae_channels": 24,
        "expected_text_dim": 5120,
        "input_latent_shape": "[B, 24, H/16, W/16]",
        "compatible_with": ["MiniMax-H3 Image VAE (24ch)", "Qwen3-VL (Layer 50)"],
        "recommended_vae": "MiniMax-H3 Image VAE (24ch 16x CNN/ViT)",
        "recommended_text_encoder": "Qwen3-VL (Layer 50 · 5120d · MiniMax-H3)",
    },
    "MiniMax-H3-Video-Ref2VA": {
        "family": "MiniMax-H3-Video",
        "params": "33B Omni Video+Audio DiT",
        "layers": "50 Blocks (Packed Ref Sequence + Alignable Guides)",
        "hidden_dim": 5376,
        "patch_size": "2×2×1 (32px/tok, 4× temp)",
        "rope": "3D Packed Media-Clock RoPE",
        "max_control_images": 12,
        "supports_control_latent_only": True,
        "supports_aligned_video_refs": True,
        "expected_vae_channels": 24,
        "expected_text_dim": 5120,
        "input_latent_shape": "[B, 24, T/4, H/16, W/16] + Guide Latents",
        "compatible_with": ["MiniMax-H3 Video 3D VAE (24ch)", "Qwen3-VL (Layer 50)"],
        "recommended_vae": "MiniMax-H3 Video 3D VAE (24ch 16x4x + Audio)",
        "recommended_text_encoder": "Qwen3-VL (Layer 50 · 5120d · MiniMax-H3)",
    },
    "MiniMax-H3-Video-FL2VA": {
        "family": "MiniMax-H3-Video",
        "params": "33B First/Last-Frame Video+Audio DiT",
        "layers": "50 Blocks (Hard Start/End Anchor Latents)",
        "hidden_dim": 5376,
        "patch_size": "2×2×1 (32px/tok, 4× temp)",
        "rope": "3D Anchored Media-Clock RoPE",
        "max_control_images": 2,
        "supports_control_latent_only": True,
        "expected_vae_channels": 24,
        "expected_text_dim": 5120,
        "input_latent_shape": "[B, 24, T/4, H/16, W/16] + First/Last Anchor",
        "compatible_with": ["MiniMax-H3 Video 3D VAE (24ch)", "Qwen3-VL (Layer 50)"],
        "recommended_vae": "MiniMax-H3 Video 3D VAE (24ch 16x4x + Audio)",
        "recommended_text_encoder": "Qwen3-VL (Layer 50 · 5120d · MiniMax-H3)",
    },
    "FLUX.2-Klein-9B": {
        "family": "FLUX.2",
        "params": "9B DiT (Base + Multi-Control Edit)",
        "layers": "8 Double + 24 Single Blocks",
        "hidden_dim": 4096,
        "patch_size": "2×2 (16px/token)",
        "rope": "4D RoPE",
        "max_control_images": 4,
        "supports_control_latent_only": True,
        "expected_vae_channels": 32,
        "expected_text_dim": 4096,
        "input_latent_shape": "[B, 32, H/8, W/8]",
        "compatible_with": ["FLUX.2 32ch VAE", "Qwen3-8B / 4B"],
        "recommended_vae": "FLUX.2 32ch VAE (32ch 8x Patch-128)",
        "recommended_text_encoder": "Qwen3-8B / 4B (Multi-Layer · 4096d · FLUX.2)",
    },
    "FLUX.2-Klein-4B": {
        "family": "FLUX.2",
        "params": "4B DiT (Base + Multi-Control Edit)",
        "layers": "5 Double + 20 Single Blocks",
        "hidden_dim": 3072,
        "patch_size": "2×2 (16px/token)",
        "rope": "4D RoPE",
        "max_control_images": 4,
        "supports_control_latent_only": True,
        "expected_vae_channels": 32,
        "expected_text_dim": 4096,
        "input_latent_shape": "[B, 32, H/8, W/8]",
        "compatible_with": ["FLUX.2 32ch VAE", "Qwen3-8B / 4B"],
        "recommended_vae": "FLUX.2 32ch VAE (32ch 8x Patch-128)",
        "recommended_text_encoder": "Qwen3-8B / 4B (Multi-Layer · 4096d · FLUX.2)",
    },
    "Qwen-Image-2.1": {
        "family": "Qwen-Image-2.1",
        "params": "7B Single-Stream DiT (RGBA + 10-Ref Edit)",
        "layers": "32 Block-Causal DiT Blocks + Prefix KV Cache",
        "hidden_dim": 4096,
        "patch_size": "1×1 (16px/token)",
        "rope": "MSRoPE-2.1",
        "max_control_images": 10,
        "supports_control_latent_only": True,
        "expected_vae_channels": 64,
        "expected_text_dim": 4096,
        "input_latent_shape": "[B, 64, H/16, W/16] (RGBA)",
        "compatible_with": ["Qwen-Image-2.1 RGBA VAE (64ch)", "Qwen3-VL-8B"],
        "recommended_vae": "Qwen-Image-2.1 RGBA VAE (64ch 16x Alpha)",
        "recommended_text_encoder": "Qwen3-VL-8B (36L · 4096d · Qwen-Image-2.1)",
    },
    "MOSS-Image": {
        "family": "MOSS-Image",
        "params": "5.1B Single-Stream DiT (Text + JSON Layout)",
        "layers": "42 Single-Stream DiT Blocks (Flow Matching)",
        "hidden_dim": 3072,
        "patch_size": "2×2 (16px/token)",
        "rope": "2D RoPE",
        "max_control_images": 4,
        "supports_control_latent_only": True,
        "expected_vae_channels": 32,
        "expected_text_dim": 4096,
        "input_latent_shape": "[B, 32, H/8, W/8]",
        "compatible_with": ["FLUX.2 32ch VAE", "Qwen3.5-9B Hybrid"],
        "recommended_vae": "FLUX.2 32ch VAE (32ch 8x Patch-128)",
        "recommended_text_encoder": "Qwen3.5-9B Hybrid (Gated-DeltaNet · 4096d · MOSS-Image)",
    },
    "LTX-2.5": {
        "family": "LTX-2.5",
        "params": "22B audio-video DiT",
        "layers": "48 audio-video transformer blocks",
        "hidden_dim": 4096,
        "patch_size": "1×1×1 (32×8× latent)",
        "rope": "3D video + audio RoPE",
        "max_control_images": 2,
        "expected_vae_channels": 128,
        "expected_text_dim": 4096,
        "input_latent_shape": "[B, 128, (F-1)/8+1, H/32, W/32]",
        "compatible_with": ["LTX-2.5 Video VAE (128ch 32x8x)", "Gemma 4 12B + projection (4096d · LTX-2.5)"],
        "recommended_vae": "LTX-2.5 Video VAE (128ch 32x8x)",
        "recommended_text_encoder": "Gemma 4 12B + projection (4096d · LTX-2.5)",
    },
    "MAGI-2": {
        "family": "MAGI-2",
        "params": "482B MoE audio-video DiT (W4A8 ConvRot256)",
        "layers": "40 layers (4 dense + 36 16-head × 256-expert MoE)",
        "hidden_dim": 8192,
        "patch_size": "1×2×2 (16×4× latent)",
        "rope": "3D RoPE + learned attention sinks",
        "max_control_images": 1,
        "expected_vae_channels": 48,
        "expected_text_dim": 5120,
        "input_latent_shape": "[B, 48, (F-1)/4+1, H/16, W/16]",
        "compatible_with": ["MAGI-2 Video VAE (48ch 16x4x Wan2.2 + EAR Audio)", "Qwen3.5-27B (Layer 61 · 5120d · MAGI-2 W4A8)"],
        "recommended_vae": "MAGI-2 Video VAE (48ch 16x4x Wan2.2 + EAR Audio)",
        "recommended_text_encoder": "Qwen3.5-27B (Layer 61 · 5120d · MAGI-2 W4A8)",
    },
    "Z-Image-Turbo": {
        "family": "Z-Image",
        "params": "6B Single-Stream DiT (Distilled 8-Step)",
        "layers": "30 Joint Blocks + 2 Noise/Context Refiners",
        "hidden_dim": 3840,
        "patch_size": "2×2 (16px/token)",
        "rope": "3D RoPE (theta=256)",
        "max_control_images": 0,
        "supports_control_latent_only": False,
        "expected_vae_channels": 16,
        "expected_text_dim": 2560,
        "input_latent_shape": "[B, 16, H/8, W/8]",
        "compatible_with": ["FLUX.1 16ch VAE (16ch 8x KL)", "Qwen3-4B (Layer -2 · 2560d · Z-Image)"],
        "recommended_vae": "FLUX.1 16ch VAE (16ch 8x KL)",
        "recommended_text_encoder": "Qwen3-4B (Layer -2 · 2560d · Z-Image)",
    },
    "Z-Image": {
        "family": "Z-Image",
        "params": "6B Single-Stream DiT (Base)",
        "layers": "30 Joint Blocks + 2 Noise/Context Refiners",
        "hidden_dim": 3840,
        "patch_size": "2×2 (16px/token)",
        "rope": "3D RoPE (theta=256)",
        "max_control_images": 0,
        "supports_control_latent_only": False,
        "expected_vae_channels": 16,
        "expected_text_dim": 2560,
        "input_latent_shape": "[B, 16, H/8, W/8]",
        "compatible_with": ["FLUX.1 16ch VAE (16ch 8x KL)", "Qwen3-4B (Layer -2 · 2560d · Z-Image)"],
        "recommended_vae": "FLUX.1 16ch VAE (16ch 8x KL)",
        "recommended_text_encoder": "Qwen3-4B (Layer -2 · 2560d · Z-Image)",
    },
    "Ideogram-4": {
        "family": "Ideogram-4",
        "params": "12B Single-Stream DiT (Typography & Design)",
        "layers": "34 Single-Stream Blocks (MRoPE + AdaLN 512d)",
        "hidden_dim": 4608,
        "patch_size": "2×2 (16px/token)",
        "rope": "3D MRoPE (theta=5M)",
        "max_control_images": 0,
        "supports_control_latent_only": False,
        "expected_vae_channels": 32,
        "expected_text_dim": 4096,
        "input_latent_shape": "[B, 128, H/16, W/16]",
        "compatible_with": ["FLUX.2 32ch VAE (32ch 8x Patch-128)", "Qwen3-VL-8B (13-Layer · 53248d · Ideogram-4)"],
        "recommended_vae": "FLUX.2 32ch VAE (32ch 8x Patch-128)",
        "recommended_text_encoder": "Qwen3-VL-8B (13-Layer · 53248d · Ideogram-4)",
    },
    "Ideogram-4.6": {
        "family": "Ideogram-4.6",
        "modality": "image",
        "params": "9.3B Single-Stream DiT (Text-to-Image & Precise Image Editing)",
        "layers": "34 Single-Stream Blocks (MRoPE + AdaLN 512d + 512ch Ref-Latent 4x4)",
        "hidden_dim": 4608,
        "patch_size": "2×2 (16px/token; 4×4 ref)",
        "rope": "3D MRoPE (theta=5M)",
        "max_control_images": 8,
        "supports_control_latent_only": True,
        "expected_vae_channels": 32,
        "expected_text_dim": 4096,
        "input_latent_shape": "[B, 128, H/16, W/16]",
        "compatible_with": ["FLUX.2 32ch VAE (32ch 8x Patch-128)", "Qwen3-VL-8B (13-Layer · 53248d · Ideogram-4)"],
        "recommended_vae": "FLUX.2 32ch VAE (32ch 8x Patch-128)",
        "recommended_text_encoder": "Qwen3-VL-8B (13-Layer · 53248d · Ideogram-4)",
    },
}

PERCEPTUAL_SPECS: dict[str, dict[str, Any]] = {
    "DINOv3-ViT-L": {
        "layers": "24 ViT-L Blocks (Patch 16)",
        "hidden_dim": 1024,
        "input_shape": "[B, 3, H, W] RGB",
        "compatible_with": ["Any Decoded RGB Media"],
    },
    "DINOv2-ViT-L": {
        "layers": "24 ViT-L Blocks (Patch 14)",
        "hidden_dim": 1024,
        "input_shape": "[B, 3, H, W] RGB",
        "compatible_with": ["Any Decoded RGB Media"],
    },
    "LPIPS-VGG16": {
        "layers": "5 VGG16 Conv Feature Stages",
        "hidden_dim": 512,
        "input_shape": "[B, 3, H, W] RGB [-1, 1]",
        "compatible_with": ["Any Decoded RGB Media"],
    },
    "SigLIP-SO400M": {
        "layers": "27 ViT-SO400M Blocks",
        "hidden_dim": 1152,
        "input_shape": "[B, 3, 384, 384] RGB",
        "compatible_with": ["Any Decoded RGB Media"],
    },
    "DreamSim": {
        "layers": "CLIP + OpenCLIP + DINO Ensemble",
        "hidden_dim": 768,
        "input_shape": "[B, 3, 224, 224] RGB",
        "compatible_with": ["Any Decoded RGB Media"],
    },
    "FFT-HighFreq": {
        "layers": "2D Fast Fourier Transform (No weights)",
        "hidden_dim": 0,
        "input_shape": "[B, C, H, W] RGB or Latent",
        "compatible_with": ["Any Media / Latent"],
    },
}


def resolve_vae_spec(name: str) -> dict[str, Any] | None:
    key = VAE_ALIASES.get(name, name)
    if key in VAE_SPECS:
        return VAE_SPECS[key]
    low = (name or "").lower()
    for k, v in VAE_SPECS.items():
        if low and (low in k.lower() or k.lower() in low):
            return v
    return None


def resolve_text_encoder_spec(name: str) -> dict[str, Any] | None:
    key = TEXT_ENCODER_ALIASES.get(name, name)
    if key in TEXT_ENCODER_SPECS:
        return TEXT_ENCODER_SPECS[key]
    low = (name or "").lower()
    prefix = low.split("(")[0].strip()
    for k, v in TEXT_ENCODER_SPECS.items():
        kl = k.lower()
        if low and (low in kl or kl in low or (prefix and prefix in kl)):
            return v
    return None


def resolve_dit_spec(name: str) -> dict[str, Any] | None:
    if name in DIT_SPECS:
        return DIT_SPECS[name]
    low = (name or "").lower()
    for k, v in DIT_SPECS.items():
        if k.lower() in low or low in k.lower():
            return v
    return None


def get_all_architecture_specs() -> dict[str, Any]:
    return {
        "vae": VAE_SPECS,
        "vae_aliases": VAE_ALIASES,
        "text_encoder": TEXT_ENCODER_SPECS,
        "text_encoder_aliases": TEXT_ENCODER_ALIASES,
        "dit_model": DIT_SPECS,
        "perceptual_loss": PERCEPTUAL_SPECS,
    }
