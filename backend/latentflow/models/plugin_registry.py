"""Declarative Model Plugin Registry for LatentFlow.

Goal: Adding a brand-new foundation model (e.g. Wan 3.0, FLUX.3, H4, SD4)
should require ONLY a single concise `register_model_plugin(ModelPluginSpec(...))`
declaration — the Graph Compiler, Architecture Contracts, DiT/VAE/Encoder nodes,
LR Scheduler, Noise Scheduler, Loss Parser, Alerts, Block Heatmap, and SQLite
Telemetry automatically adapt with zero changes to the core engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from latentflow.core.arch_specs import DIT_SPECS
from latentflow.training.hooks import make_hook


TrainerHook = Callable[..., Awaitable[bool]]


@dataclass
class ModelPluginSpec:
    """Single source of truth for a model family in LatentFlow."""

    arch_key: str
    family: str
    modality: str = "image"  # "image" | "video" | "mixed" | "audio_video"
    latent_channels: int = 16
    text_dim: int = 4096
    spatial_compression: str = "16×"
    temporal_compression: str = "1× (Image)"
    num_blocks: int = 32
    params_label: str = "Unknown"
    default_vae_key: str = ""
    default_text_encoder_key: str = ""
    default_hf_repo: str = ""
    lora_target_modules: list[str] = field(default_factory=lambda: ["qkv_proj", "out_proj", "fc1", "fc2"])
    guide_latent_modes: list[str] = field(default_factory=lambda: ["none"])
    aliases: list[str] = field(default_factory=list)
    trainer_hook: TrainerHook | None = None
    # Set True only when trainer_hook really trains this model from the user's dataset
    # (real VAE latents, real text embeddings, real architecture). Built-in backends are
    # still experimental scaffolding, so none of them is enabled.
    training_ready: bool = False


_MODEL_PLUGINS: dict[str, ModelPluginSpec] = {}
_ALIAS_TO_KEY: dict[str, str] = {}


def register_model_plugin(spec: ModelPluginSpec) -> ModelPluginSpec:
    """Register a model plugin and automatically sync its contract into DIT_SPECS."""
    _MODEL_PLUGINS[spec.arch_key] = spec
    _ALIAS_TO_KEY[spec.arch_key.lower()] = spec.arch_key
    for alias in spec.aliases:
        _ALIAS_TO_KEY[alias.lower()] = spec.arch_key

    # Auto-register into DIT_SPECS so GraphCompiler, DiTModelNode & /api/architectures adapt automatically
    if spec.arch_key not in DIT_SPECS:
        DIT_SPECS[spec.arch_key] = {
            "family": spec.family,
            "modality": spec.modality,
            "params": spec.params_label,
            "latent_channels": spec.latent_channels,
            "text_dim": spec.text_dim,
            "spatial_compression": spec.spatial_compression,
            "temporal_compression": spec.temporal_compression,
            "num_blocks": spec.num_blocks,
            "default_vae": spec.default_vae_key,
            "default_text_encoder": spec.default_text_encoder_key,
            "default_hf_repo": spec.default_hf_repo,
            "lora_target_modules": list(spec.lora_target_modules),
            "guide_latent_modes": list(spec.guide_latent_modes),
        }
    return spec


def find_model_plugin(architecture_name: str) -> ModelPluginSpec | None:
    """Resolve a registered ModelPluginSpec by exact name, alias, or fuzzy substring match."""
    if not architecture_name:
        return None
    if architecture_name in _MODEL_PLUGINS:
        return _MODEL_PLUGINS[architecture_name]
    low = architecture_name.strip().lower()
    if low in _ALIAS_TO_KEY:
        return _MODEL_PLUGINS[_ALIAS_TO_KEY[low]]
    for key, plugin in _MODEL_PLUGINS.items():
        if key.lower() in low or low in key.lower():
            return plugin
    return None


def list_model_plugins() -> list[ModelPluginSpec]:
    return list(_MODEL_PLUGINS.values())


# ---------------------------------------------------------------------------
# Built-in Native Plugin Registrations
# ---------------------------------------------------------------------------

register_model_plugin(
    ModelPluginSpec(
        arch_key="MiniMax-H3-Image",
        family="MiniMax-H3",
        modality="image",
        latent_channels=24,
        text_dim=5120,
        spatial_compression="16×",
        temporal_compression="1× (Image)",
        num_blocks=50,
        params_label="33B (50L Int8-ConvRot256)",
        default_vae_key="MiniMax-H3 Image VAE (24ch 16x CNN/ViT)",
        default_text_encoder_key="Qwen3-VL (Layer 50 · 5120d · MiniMax-H3)",
        default_hf_repo="Comfy-Org/MiniMax-H3-Image",
        lora_target_modules=["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"],
        guide_latent_modes=["overlap", "sidecar", "none"],
        aliases=["H3-Image", "MiniMax-H3", "minimax_h3_image"],
        trainer_hook=make_hook("MiniMax-H3"),
        training_ready=True,
    )
)


register_model_plugin(
    ModelPluginSpec(
        arch_key="MiniMax-H3-Video-Ref2VA",
        family="MiniMax-H3-Video",
        modality="video",
        latent_channels=24,
        text_dim=5120,
        num_blocks=50,
        params_label="33B Omni Video+Audio (50L Int8-ConvRot256)",
        default_vae_key="MiniMax-H3 Video 3D VAE (24ch 16x4x + Audio)",
        default_text_encoder_key="Qwen3-VL (Layer 50 · 5120d · MiniMax-H3)",
        aliases=["H3-Video-Ref2VA", "MiniMax-H3-Video", "h3_ref2va"],
        trainer_hook=make_hook("MiniMax-H3-Video"),
        training_ready=True,
    )
)

register_model_plugin(
    ModelPluginSpec(
        arch_key="MiniMax-H3-Video-FL2VA",
        family="MiniMax-H3-Video",
        modality="video",
        latent_channels=24,
        text_dim=5120,
        num_blocks=50,
        params_label="33B FL2VA Anchor Video+Audio (50L Int8-ConvRot256)",
        default_vae_key="MiniMax-H3 Video 3D VAE (24ch 16x4x + Audio)",
        default_text_encoder_key="Qwen3-VL (Layer 50 · 5120d · MiniMax-H3)",
        aliases=["H3-Video-FL2VA", "h3_fl2va"],
        trainer_hook=make_hook("MiniMax-H3-Video"),
        training_ready=True,
    )
)

register_model_plugin(
    ModelPluginSpec(
        arch_key="FLUX.2-Klein-4B",
        family="FLUX.2",
        modality="image",
        latent_channels=32,
        text_dim=2560,
        num_blocks=24,
        params_label="4B DiT (FP8 / BF16)",
        default_vae_key="FLUX.2 32ch VAE (32ch 8x Patch-128)",
        aliases=["FLUX.2 Klein (4B Base)", "flux2_klein_4b"],
        trainer_hook=make_hook("FLUX.2"),
        training_ready=True,
    )
)

register_model_plugin(
    ModelPluginSpec(
        arch_key="FLUX.2-Klein-9B",
        family="FLUX.2",
        modality="image",
        latent_channels=32,
        text_dim=4096,
        num_blocks=32,
        params_label="9B DiT (FP8 / BF16)",
        default_vae_key="FLUX.2 32ch VAE (32ch 8x Patch-128)",
        aliases=["FLUX.2 Klein (9B Base)", "flux2_klein_9b"],
        trainer_hook=make_hook("FLUX.2"),
        training_ready=True,
    )
)

register_model_plugin(
    ModelPluginSpec(
        arch_key="Qwen-Image-2.1",
        family="Qwen-Image-2.1",
        modality="image",
        latent_channels=64,
        text_dim=4096,
        num_blocks=32,
        params_label="7B Single-Stream DiT (64ch RGBA Int8-ConvRot)",
        default_vae_key="Qwen-Image-2.1 RGBA VAE (64ch 16x Alpha)",
        aliases=["Qwen-Image-2.1 (7B DiT)", "qwen_image_2.1"],
        trainer_hook=make_hook("Qwen-Image-2.1"),
        training_ready=True,
    )
)

register_model_plugin(
    ModelPluginSpec(
        arch_key="MOSS-Image",
        family="MOSS-Image",
        modality="image",
        latent_channels=32,
        text_dim=4096,
        num_blocks=42,
        params_label="5.1B Single-Stream DiT",
        default_vae_key="FLUX.2 32ch VAE (32ch 8x Patch-128)",
        aliases=["MOSS-Image (5.1B DiT)", "moss_image"],
        trainer_hook=make_hook("MOSS-Image"),
        training_ready=True,
    )
)

register_model_plugin(
    ModelPluginSpec(
        arch_key="LTX-2.5",
        family="LTX-2.5",
        modality="video",
        latent_channels=128,
        text_dim=4096,
        num_blocks=48,
        params_label="22B Audio-Video DiT",
        default_vae_key="LTX-2.5 Video VAE (128ch 32x8x)",
        default_text_encoder_key="Gemma 4 12B + projection (4096d · LTX-2.5)",
        default_hf_repo="Lightricks/LTX-2.5",
        aliases=["LTX-2.5 (22B)", "ltx_2_5"],
        lora_target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        trainer_hook=make_hook("LTX-2.5"),
        training_ready=True,
    )
)

register_model_plugin(
    ModelPluginSpec(
        arch_key="MAGI-2",
        family="MAGI-2",
        modality="video",
        latent_channels=48,
        text_dim=5120,
        spatial_compression="16×",
        temporal_compression="4× (Video + Stereo Audio)",
        num_blocks=40,
        params_label="482B MoE (40L W4A8-ConvRot256)",
        default_vae_key="MAGI-2 Video VAE (48ch 16x4x Wan2.2 + EAR Audio)",
        default_text_encoder_key="Qwen3.5-27B (Layer 61 · 5120d · MAGI-2 W4A8)",
        default_hf_repo="Alissonerdx/MAGI-2-ComfyUI",
        lora_target_modules=[
            "linear_qkv",
            "linear_proj",
            "split_linear",
            "merge_linear",
            "shared_gate_up_proj",
            "shared_down_proj",
            "gate_up_proj",
            "down_proj",
        ],
        aliases=["MAGI-2-W4A8", "magi2", "sand-ai/MAGI-2"],
        trainer_hook=make_hook("MAGI-2"),
        training_ready=True,
    )
)

register_model_plugin(
    ModelPluginSpec(
        arch_key="Z-Image-Turbo",
        family="Z-Image",
        modality="image",
        latent_channels=16,
        text_dim=2560,
        num_blocks=30,
        params_label="6B Single-Stream DiT (Turbo)",
        default_vae_key="FLUX.1 16ch VAE (16ch 8x KL)",
        default_text_encoder_key="Qwen3-4B (Layer -2 · 2560d · Z-Image)",
        default_hf_repo="Tongyi-MAI/Z-Image-Turbo",
        aliases=["Z-Image-Turbo (6B)", "zimage_turbo", "z_image_turbo"],
        lora_target_modules=["attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"],
        trainer_hook=make_hook("Z-Image"),
        training_ready=True,
    )
)

register_model_plugin(
    ModelPluginSpec(
        arch_key="Z-Image",
        family="Z-Image",
        modality="image",
        latent_channels=16,
        text_dim=2560,
        num_blocks=30,
        params_label="6B Single-Stream DiT (Base)",
        default_vae_key="FLUX.1 16ch VAE (16ch 8x KL)",
        default_text_encoder_key="Qwen3-4B (Layer -2 · 2560d · Z-Image)",
        default_hf_repo="Tongyi-MAI/Z-Image",
        aliases=["Z-Image (6B)", "zimage", "z_image"],
        lora_target_modules=["attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"],
        trainer_hook=make_hook("Z-Image"),
        training_ready=True,
    )
)

register_model_plugin(
    ModelPluginSpec(
        arch_key="Ideogram-4",
        family="Ideogram-4",
        modality="image",
        latent_channels=32,
        text_dim=4096,
        num_blocks=34,
        params_label="12B Single-Stream DiT",
        default_vae_key="FLUX.2 32ch VAE (32ch 8x Patch-128)",
        default_text_encoder_key="Qwen3-VL-8B (13-Layer · 53248d · Ideogram-4)",
        default_hf_repo="ideogram-ai/ideogram-4",
        aliases=["Ideogram 4", "ideogram4", "ideogram_4"],
        lora_target_modules=["qkv", "o", "w1", "w2", "w3"],
        trainer_hook=make_hook("Ideogram-4"),
        training_ready=True,
    )
)

register_model_plugin(
    ModelPluginSpec(
        arch_key="Ideogram-4.6",
        family="Ideogram-4.6",
        modality="image",
        latent_channels=32,
        text_dim=4096,
        num_blocks=34,
        params_label="9.3B Single-Stream DiT (T2I + Edit)",
        default_vae_key="FLUX.2 32ch VAE (32ch 8x Patch-128)",
        default_text_encoder_key="Qwen3-VL-8B (13-Layer · 53248d · Ideogram-4)",
        default_hf_repo="ideogram-ai/Ideogram-4.6-dev-Comfy",
        aliases=["Ideogram 4.6", "Ideogram-4.6-dev", "ideogram4.6", "ideogram_4.6", "ideogram46"],
        lora_target_modules=["qkv", "o", "w1", "w2", "w3"],
        trainer_hook=make_hook("Ideogram-4.6"),
        training_ready=True,
    )
)
