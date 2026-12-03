from __future__ import annotations

from typing import Any
from .base import BaseModelAdapter, ModelCapabilities, ModelDescriptor, register_model


@register_model
class H3ImageAdapter(BaseModelAdapter):
    """
    MiniMax-H3-Image (Hailuo) Adapter — MiniMaxAI/MiniMax-H3-Image.
    - Backbone: 33.1B dense single-stream DiT (50 layers, hidden=5376, 56 heads, 3D RoPE, 2x2 patch = 32px/token)
    - Text Encoder: Qwen3-VL (layer 50 hidden states)
    - Image VAE: Hybrid CNN Encoder + 24-layer 2D ViT Decoder (16x spatial downsample, 24 latent channels)
    """

    descriptor = ModelDescriptor(
        id="h3_image",
        display_name="MiniMax-H3-Image (Hailuo 33B DiT)",
        family="MiniMax-H3",
        default_repo_id="MiniMaxAI/MiniMax-H3-Image",
        recommended_vram_gb=24,
        description="MiniMax Hailuo H3-Image 33.1B single-stream DiT (50 layers) with Qwen3-VL encoder and 24ch 16x hybrid CNN/ViT VAE.",
        capabilities=ModelCapabilities(
            modality="image",
            uses_external_text_encoder=True,   # Qwen3-VL (Layer 50)
            uses_external_vae=True,            # 24ch 16x CNN-Enc / 2D-ViT-Dec
            supports_edit_training=True,
            supports_guide_conditioning=True,
            supports_lora=True,
            supports_fp8=True,
            supports_block_swap=True,
            supports_expert_parallel=False,
            default_objective="flow_matching",
            default_lora_targets=["to_q", "to_k", "to_v", "to_out.0", "ffn.w1", "ffn.w2", "ffn.w3"],
            export_formats=["comfyui", "diffusers", "musubi"],
        ),
    )

    def build_training_config(self, node_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "adapter": self.descriptor.id,
            "repo_id": node_params.get("model_id", self.descriptor.default_repo_id),
            "quantization": node_params.get("quantization", "fp8_e4m3"),
            "block_swap_layers": int(node_params.get("block_swap_layers", 12)),
            "dit_layers": 50,
            "hidden_size": 5376,
            "vae_channels": 24,
            "vae_downsample": 16,
            "patch_size": 2,
            "text_encoder": "Qwen3-VL (Layer 50)",
            "timestep_sampling": "logit_normal",
            "shift": 3.0,
        }

    def get_lora_target_modules(self, custom_targets: str | None = None) -> list[str]:
        if custom_targets and custom_targets.strip():
            return [t.strip() for t in custom_targets.split(",") if t.strip()]
        return list(self.descriptor.capabilities.default_lora_targets)
