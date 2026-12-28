from __future__ import annotations

from typing import Any
from .base import BaseModelAdapter, ModelCapabilities, ModelDescriptor, register_model


@register_model
class FluxKleinAdapter(BaseModelAdapter):
    """FLUX.2 Klein (4B & 9B Base) Adapter — supports Generation & Edit Training."""

    descriptor = ModelDescriptor(
        id="flux_klein",
        display_name="FLUX.2 Klein (4B / 9B Base)",
        family="FLUX.2",
        default_repo_id="black-forest-labs/FLUX.2-klein-base-4B",
        recommended_vram_gb=24,
        description="Compact high-speed FLUX.2 Klein Base DiT; trained LoRAs transfer cleanly to 4-step distilled inference.",
        capabilities=ModelCapabilities(
            modality="image",
            uses_external_text_encoder=True,
            uses_external_vae=True,
            supports_edit_training=True,
            supports_guide_conditioning=True,
            supports_lora=True,
            supports_fp8=True,
            supports_block_swap=True,
            default_objective="flow_matching",
            default_lora_targets=["to_q", "to_k", "to_v", "to_out.0", "proj_mlp"],
            export_formats=["comfyui", "diffusers", "ai_toolkit"],
        ),
    )

    def build_training_config(self, node_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "adapter": self.descriptor.id,
            "repo_id": node_params.get("model_id", self.descriptor.default_repo_id),
            "quantization": node_params.get("quantization", "none (bf16)"),
            "is_edit_training": bool(node_params.get("is_edit_training", False)),
            "timestep_sampling": "sigmoid",
        }

    def get_lora_target_modules(self, custom_targets: str | None = None) -> list[str]:
        if custom_targets and custom_targets.strip():
            return [t.strip() for t in custom_targets.split(",") if t.strip()]
        return list(self.descriptor.capabilities.default_lora_targets)


@register_model
class LTX25Adapter(BaseModelAdapter):
    """LTX-2.5 audio-video DiT adapter (descriptor only; training is not implemented yet)."""

    descriptor = ModelDescriptor(
        id="ltx_2_5",
        display_name="LTX-2.5 (22B Audio-Video)",
        family="LTX-2.5",
        default_repo_id="Lightricks/LTX-2.5",
        recommended_vram_gb=48,
        description="22B audio-video diffusion transformer with Gemma 4 text encoding.",
        capabilities=ModelCapabilities(
            modality="video",
            uses_external_text_encoder=True,
            uses_external_vae=True,
            supports_edit_training=False,
            supports_guide_conditioning=True,
            supports_lora=True,
            supports_fp8=True,
            supports_block_swap=True,
            default_objective="flow_matching",
            default_lora_targets=["to_q", "to_k", "to_v", "to_out.0"],
            export_formats=["comfyui", "diffusers"],
        ),
    )

    def build_training_config(self, node_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "adapter": self.descriptor.id,
            "repo_id": node_params.get("model_id", self.descriptor.default_repo_id),
            "quantization": node_params.get("quantization", "fp8_e4m3"),
            "block_swap_layers": int(node_params.get("block_swap_layers", 8)),
            "temporal_tiling": True,
        }

    def get_lora_target_modules(self, custom_targets: str | None = None) -> list[str]:
        if custom_targets and custom_targets.strip():
            return [t.strip() for t in custom_targets.split(",") if t.strip()]
        return list(self.descriptor.capabilities.default_lora_targets)



@register_model
class MiniMaxH3VideoRef2VAAdapter(BaseModelAdapter):
    """MiniMax H3 Video Ref2VA (Omni-Reference to Video+Audio, up to 12 refs + align_video_refs + control_latent_only)."""

    descriptor = ModelDescriptor(
        id="minimax_h3_video_ref2va",
        display_name="MiniMax-H3-Video-Ref2VA",
        family="MiniMax-H3",
        default_repo_id="MiniMaxAI/MiniMax-H3-Video-Ref2VA",
        recommended_vram_gb=24,
        description="Omni-reference Video+Audio DiT supporting up to 12 mixed refs (images, videos, audio), align_video_refs (IC-LoRA RoPE), and control_latent_only bypass.",
        capabilities=ModelCapabilities(
            modality="video",
            uses_external_text_encoder=True,
            uses_external_vae=True,
            supports_edit_training=True,
            supports_guide_conditioning=True,
            supports_lora=True,
            supports_fp8=True,
            supports_block_swap=True,
            default_objective="flow_matching",
            default_lora_targets=["to_q", "to_k", "to_v", "to_out.0", "adaln_proj"],
            export_formats=["comfyui", "ai_toolkit", "diffusers"],
        ),
    )

    def build_training_config(self, node_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "adapter": self.descriptor.id,
            "repo_id": node_params.get("model_id", self.descriptor.default_repo_id),
            "num_control_images": int(node_params.get("num_control_images", 2)),
            "control_latent_only": bool(node_params.get("control_latent_only", True)),
            "align_video_refs": bool(node_params.get("align_video_refs", False)),
            "quantization": node_params.get("quantization", "int8convrot"),
            "block_swap_layers": int(node_params.get("block_swap_layers", 20)),
        }

    def get_lora_target_modules(self, custom_targets: str | None = None) -> list[str]:
        if custom_targets and custom_targets.strip():
            return [t.strip() for t in custom_targets.split(",") if t.strip()]
        return list(self.descriptor.capabilities.default_lora_targets)


@register_model
class MiniMaxH3VideoFL2VAAdapter(BaseModelAdapter):
    """MiniMax H3 Video FL2VA (First/Last-Frame to Video+Audio)."""

    descriptor = ModelDescriptor(
        id="minimax_h3_video_fl2va",
        display_name="MiniMax-H3-Video-FL2VA",
        family="MiniMax-H3",
        default_repo_id="MiniMaxAI/MiniMax-H3-Video-FL2VA",
        recommended_vram_gb=24,
        description="First/Last-Frame anchored Video+Audio DiT with hard spatial endpoint latent constraints and stereo audio synthesis.",
        capabilities=ModelCapabilities(
            modality="video",
            uses_external_text_encoder=True,
            uses_external_vae=True,
            supports_edit_training=True,
            supports_guide_conditioning=True,
            supports_lora=True,
            supports_fp8=True,
            supports_block_swap=True,
            default_objective="flow_matching",
            default_lora_targets=["to_q", "to_k", "to_v", "to_out.0", "adaln_proj"],
            export_formats=["comfyui", "ai_toolkit", "diffusers"],
        ),
    )

    def build_training_config(self, node_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "adapter": self.descriptor.id,
            "repo_id": node_params.get("model_id", self.descriptor.default_repo_id),
            "fl2va_anchor_mode": str(node_params.get("fl2va_anchor_mode", "first_and_last")),
            "control_latent_only": bool(node_params.get("control_latent_only", True)),
            "quantization": node_params.get("quantization", "int8convrot"),
            "block_swap_layers": int(node_params.get("block_swap_layers", 20)),
        }

    def get_lora_target_modules(self, custom_targets: str | None = None) -> list[str]:
        if custom_targets and custom_targets.strip():
            return [t.strip() for t in custom_targets.split(",") if t.strip()]
        return list(self.descriptor.capabilities.default_lora_targets)


@register_model
class FluxKlein4BAdapter(BaseModelAdapter):
    """FLUX.2 Klein 4B Base + Multi-Control Edit Adapter."""

    descriptor = ModelDescriptor(
        id="flux2_klein_4b",
        display_name="FLUX.2-Klein-4B",
        family="FLUX.2",
        default_repo_id="black-forest-labs/FLUX.2-klein-base-4B",
        recommended_vram_gb=12,
        description="Fast 4B DiT (5 double + 20 single blocks) with 32ch AutoencoderKLFlux2, Qwen3-4B, and multi-control image editing.",
        capabilities=ModelCapabilities(
            modality="image",
            uses_external_text_encoder=True,
            uses_external_vae=True,
            supports_edit_training=True,
            supports_guide_conditioning=True,
            supports_lora=True,
            supports_fp8=True,
            supports_block_swap=True,
            default_objective="flow_matching",
            default_lora_targets=["to_q", "to_k", "to_v", "to_out.0", "proj_mlp"],
            export_formats=["comfyui", "diffusers", "ai_toolkit"],
        ),
    )

    def build_training_config(self, node_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "adapter": self.descriptor.id,
            "repo_id": node_params.get("model_id", self.descriptor.default_repo_id),
            "is_edit_training": bool(node_params.get("is_edit_training", False)),
            "num_control_images": int(node_params.get("num_control_images", 1)),
            "quantization": node_params.get("quantization", "bf16"),
        }

    def get_lora_target_modules(self, custom_targets: str | None = None) -> list[str]:
        if custom_targets and custom_targets.strip():
            return [t.strip() for t in custom_targets.split(",") if t.strip()]
        return list(self.descriptor.capabilities.default_lora_targets)


@register_model
class QwenImage21Adapter(BaseModelAdapter):
    """Qwen-Image-2.1 (7B 32L Single-Stream DiT + 64ch 16x RGBA VAE + Qwen3-VL-8B up to 10 control refs)."""

    descriptor = ModelDescriptor(
        id="qwen_image_2_1",
        display_name="Qwen-Image-2.1",
        family="Qwen-Image-2.1",
        default_repo_id="Qwen/Qwen-Image-2.1",
        recommended_vram_gb=16,
        description="7B 32-layer block-causal DiT with native 64ch 16x RGBA alpha VAE and Qwen3-VL-8B supporting up to 10 control images.",
        capabilities=ModelCapabilities(
            modality="image",
            uses_external_text_encoder=True,
            uses_external_vae=True,
            supports_edit_training=True,
            supports_guide_conditioning=True,
            supports_lora=True,
            supports_fp8=True,
            supports_block_swap=True,
            default_objective="flow_matching",
            default_lora_targets=["to_q", "to_k", "to_v", "to_out.0"],
            export_formats=["comfyui", "diffusers"],
        ),
    )

    def build_training_config(self, node_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "adapter": self.descriptor.id,
            "repo_id": node_params.get("model_id", self.descriptor.default_repo_id),
            "num_control_images": int(node_params.get("num_control_images", 2)),
            "rgba_alpha_channel": bool(node_params.get("rgba_alpha_channel", False)),
            "quantization": node_params.get("quantization", "fp8_e4m3"),
        }

    def get_lora_target_modules(self, custom_targets: str | None = None) -> list[str]:
        if custom_targets and custom_targets.strip():
            return [t.strip() for t in custom_targets.split(",") if t.strip()]
        return list(self.descriptor.capabilities.default_lora_targets)


@register_model
class MossImageAdapter(BaseModelAdapter):
    """MOSS-Image (5.1B 42L Single-Stream DiT + Qwen3.5-9B Hybrid + FLUX.2 32ch VAE)."""

    descriptor = ModelDescriptor(
        id="moss_image",
        display_name="MOSS-Image",
        family="MOSS-Image",
        default_repo_id="OpenMOSS-Team/MOSS-Image-SFT",
        recommended_vram_gb=16,
        description="5.1B 42-layer single-stream DiT with Qwen3.5-9B Gated-DeltaNet text encoder and FLUX.2 32ch VAE for long-form text & JSON layout synthesis.",
        capabilities=ModelCapabilities(
            modality="image",
            uses_external_text_encoder=True,
            uses_external_vae=True,
            supports_edit_training=True,
            supports_guide_conditioning=True,
            supports_lora=True,
            supports_fp8=True,
            supports_block_swap=True,
            default_objective="flow_matching",
            default_lora_targets=["to_q", "to_k", "to_v", "to_out.0"],
            export_formats=["comfyui", "diffusers"],
        ),
    )

    def build_training_config(self, node_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "adapter": self.descriptor.id,
            "repo_id": node_params.get("model_id", self.descriptor.default_repo_id),
            "quantization": node_params.get("quantization", "bf16"),
            "uncond_skip_layers": [22],
        }

    def get_lora_target_modules(self, custom_targets: str | None = None) -> list[str]:
        if custom_targets and custom_targets.strip():
            return [t.strip() for t in custom_targets.split(",") if t.strip()]
        return list(self.descriptor.capabilities.default_lora_targets)


@register_model
class ZImageTurboAdapter(BaseModelAdapter):
    """Z-Image Turbo (6B 30L Single-Stream DiT + Qwen3-4B + FLUX.1 16ch KL VAE)."""

    descriptor = ModelDescriptor(
        id="z_image_turbo",
        display_name="Z-Image-Turbo",
        family="Z-Image",
        default_repo_id="Tongyi-MAI/Z-Image-Turbo",
        recommended_vram_gb=12,
        description="6B 30-layer single-stream DiT (distilled 8-step) with Qwen3-4B text encoder and FLUX.1 16ch KL VAE.",
        capabilities=ModelCapabilities(
            modality="image",
            uses_external_text_encoder=True,
            uses_external_vae=True,
            supports_edit_training=False,
            supports_guide_conditioning=False,
            supports_lora=True,
            supports_fp8=True,
            supports_block_swap=True,
            default_objective="flow_matching",
            default_lora_targets=["attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0"],
            export_formats=["comfyui", "diffusers"],
        ),
    )

    def build_training_config(self, node_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "adapter": self.descriptor.id,
            "repo_id": node_params.get("model_id", self.descriptor.default_repo_id),
            "quantization": node_params.get("quantization", "bf16"),
            "flow_shift": 3.0,
        }

    def get_lora_target_modules(self, custom_targets: str | None = None) -> list[str]:
        if custom_targets and custom_targets.strip():
            return [t.strip() for t in custom_targets.split(",") if t.strip()]
        return list(self.descriptor.capabilities.default_lora_targets)


@register_model
class ZImageAdapter(BaseModelAdapter):
    """Z-Image Base (6B 30L Single-Stream DiT + Qwen3-4B + FLUX.1 16ch KL VAE)."""

    descriptor = ModelDescriptor(
        id="z_image",
        display_name="Z-Image",
        family="Z-Image",
        default_repo_id="Tongyi-MAI/Z-Image",
        recommended_vram_gb=12,
        description="6B 30-layer base single-stream DiT with Qwen3-4B text encoder and FLUX.1 16ch KL VAE.",
        capabilities=ModelCapabilities(
            modality="image",
            uses_external_text_encoder=True,
            uses_external_vae=True,
            supports_edit_training=False,
            supports_guide_conditioning=False,
            supports_lora=True,
            supports_fp8=True,
            supports_block_swap=True,
            default_objective="flow_matching",
            default_lora_targets=["attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0"],
            export_formats=["comfyui", "diffusers"],
        ),
    )

    def build_training_config(self, node_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "adapter": self.descriptor.id,
            "repo_id": node_params.get("model_id", self.descriptor.default_repo_id),
            "quantization": node_params.get("quantization", "bf16"),
            "flow_shift": 3.0,
        }

    def get_lora_target_modules(self, custom_targets: str | None = None) -> list[str]:
        if custom_targets and custom_targets.strip():
            return [t.strip() for t in custom_targets.split(",") if t.strip()]
        return list(self.descriptor.capabilities.default_lora_targets)


@register_model
class Ideogram4Adapter(BaseModelAdapter):
    """Ideogram 4 (12B 34L Single-Stream DiT + 13-layer Qwen3-VL-8B + FLUX.2 32ch VAE)."""

    descriptor = ModelDescriptor(
        id="ideogram_4",
        display_name="Ideogram-4",
        family="Ideogram-4",
        default_repo_id="ideogram-ai/ideogram-4",
        recommended_vram_gb=16,
        description="12B 34-layer single-stream DiT with 13-layer Qwen3-VL-8B conditioning and FLUX.2 32ch KL VAE.",
        capabilities=ModelCapabilities(
            modality="image",
            uses_external_text_encoder=True,
            uses_external_vae=True,
            supports_edit_training=False,
            supports_guide_conditioning=False,
            supports_lora=True,
            supports_fp8=True,
            supports_block_swap=True,
            default_objective="flow_matching",
            default_lora_targets=["qkv", "o", "w1", "w2", "w3"],
            export_formats=["comfyui", "diffusers"],
        ),
    )

    def build_training_config(self, node_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "adapter": self.descriptor.id,
            "repo_id": node_params.get("model_id", self.descriptor.default_repo_id),
            "quantization": node_params.get("quantization", "bf16"),
        }

    def get_lora_target_modules(self, custom_targets: str | None = None) -> list[str]:
        if custom_targets and custom_targets.strip():
            return [t.strip() for t in custom_targets.split(",") if t.strip()]
        return list(self.descriptor.capabilities.default_lora_targets)


@register_model
class Ideogram4_6Adapter(Ideogram4Adapter):
    """Ideogram 4.6 dev (9.3B 34L Single-Stream DiT + 512ch Ref-Latent Editing + 13-layer Qwen3-VL-8B + FLUX.2 32ch VAE)."""

    descriptor = ModelDescriptor(
        id="ideogram_4_6",
        display_name="Ideogram-4.6",
        family="Ideogram-4.6",
        default_repo_id="ideogram-ai/Ideogram-4.6-dev-Comfy",
        recommended_vram_gb=16,
        description="Ideogram 4.6 dev: 9.3B 34-layer single-stream DiT with 512ch 4x4 reference-image latent editing, 13-layer Qwen3-VL-8B conditioning, and FLUX.2 32ch KL VAE (BF16 & INT8 ConvRot).",
        capabilities=ModelCapabilities(
            modality="image",
            uses_external_text_encoder=True,
            uses_external_vae=True,
            supports_edit_training=True,
            supports_guide_conditioning=True,
            supports_lora=True,
            supports_fp8=True,
            supports_block_swap=True,
            default_objective="flow_matching",
            default_lora_targets=["qkv", "o", "w1", "w2", "w3"],
            export_formats=["comfyui", "diffusers"],
        ),
    )


@register_model
class MAGI2Adapter(BaseModelAdapter):
    """MAGI-2 482B MoE audio-video DiT adapter (W4A8 ConvRot streaming LoRA)."""

    descriptor = ModelDescriptor(
        id="magi2",
        display_name="MAGI-2 (482B MoE W4A8 Audio-Video)",
        family="MAGI-2",
        default_repo_id="Alissonerdx/MAGI-2-ComfyUI",
        recommended_vram_gb=24,
        description="482B MoE audio-video diffusion transformer quantized to ComfyUI W4A8 ConvRot256 with layer streaming LoRA training.",
        capabilities=ModelCapabilities(
            modality="video",
            uses_external_text_encoder=True,
            uses_external_vae=True,
            supports_edit_training=False,
            supports_guide_conditioning=True,
            supports_lora=True,
            supports_fp8=False,
            supports_block_swap=True,
            default_objective="flow_matching",
            default_lora_targets=[
                "linear_qkv",
                "linear_proj",
                "split_linear",
                "merge_linear",
                "shared_gate_up_proj",
                "shared_down_proj",
            ],
            export_formats=["comfyui"],
        ),
    )

    def build_training_config(self, node_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "adapter": self.descriptor.id,
            "repo_id": node_params.get("model_id", self.descriptor.default_repo_id),
            "quantization": node_params.get("quantization", "w4a8"),
            "block_swap_layers": int(node_params.get("block_swap_layers", -1)),
            "temporal_tiling": True,
        }

    def get_lora_target_modules(self, custom_targets: str | None = None) -> list[str]:
        if custom_targets and custom_targets.strip():
            return [t.strip() for t in custom_targets.split(",") if t.strip()]
        return list(self.descriptor.capabilities.default_lora_targets)
