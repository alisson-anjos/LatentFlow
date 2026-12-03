from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal
from pydantic import BaseModel, Field


class ModelCapabilities(BaseModel):
    """Declares what a model architecture supports so the shared core adapts automatically."""

    modality: Literal["image", "video", "audio", "llm", "vlm"]
    uses_external_text_encoder: bool = True
    uses_external_vae: bool = True
    supports_edit_training: bool = False
    supports_guide_conditioning: bool = False
    supports_lora: bool = True
    supports_fp8: bool = True
    supports_block_swap: bool = True
    supports_expert_parallel: bool = False
    default_objective: Literal["flow_matching", "v_prediction", "epsilon"] = "flow_matching"
    default_lora_targets: list[str] = Field(default_factory=lambda: ["to_q", "to_k", "to_v", "to_out.0"])
    export_formats: list[str] = Field(default_factory=lambda: ["diffusers", "comfyui"])


class ModelDescriptor(BaseModel):
    id: str
    display_name: str
    family: str
    default_repo_id: str
    recommended_vram_gb: int
    description: str
    capabilities: ModelCapabilities


class BaseModelAdapter(ABC):
    """
    Plugin interface for all generative models in LatentFlow.
    Shared concerns (bucketing, augmentation, VLM curation, caching, loss AST,
    optimizers, Multi-GPU, telemetry) live in the core engine; each model only
    implements its architecture-specific loading, forward pass, and export hooks.
    """

    descriptor: ModelDescriptor

    @classmethod
    def get_descriptor(cls) -> ModelDescriptor:
        return cls.descriptor

    @abstractmethod
    def build_training_config(self, node_params: dict[str, Any]) -> dict[str, Any]:
        """Normalizes node parameters into a model-specific training configuration."""

    @abstractmethod
    def get_lora_target_modules(self, custom_targets: str | None = None) -> list[str]:
        """Returns target linear/attention/MoE modules for LoRA injection."""

    def get_export_metadata(self, lora_rank: int, lora_alpha: int) -> dict[str, Any]:
        return {
            "lf_model_id": self.descriptor.id,
            "lf_family": self.descriptor.family,
            "ss_network_dim": str(lora_rank),
            "ss_network_alpha": str(lora_alpha),
            "format": "safetensors",
        }


class ModelRegistry:
    """Central registry of all supported Model Adapters."""

    _adapters: dict[str, type[BaseModelAdapter]] = {}

    @classmethod
    def register(cls, adapter_cls: type[BaseModelAdapter]) -> type[BaseModelAdapter]:
        cls._adapters[adapter_cls.descriptor.id] = adapter_cls
        return adapter_cls

    @classmethod
    def get(cls, model_id: str) -> type[BaseModelAdapter] | None:
        return cls._adapters.get(model_id)

    @classmethod
    def list_descriptors(cls) -> list[ModelDescriptor]:
        return [a.get_descriptor() for a in cls._adapters.values()]

    @classmethod
    def all_ids(cls) -> list[str]:
        return list(cls._adapters.keys())


def register_model(adapter_cls: type[BaseModelAdapter]) -> type[BaseModelAdapter]:
    return ModelRegistry.register(adapter_cls)
