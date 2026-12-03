"""The FLUX.2 Klein sizes: which repository, transformer shape and text encoder shape belong together."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from latentflow.models.flux2_native.text_encoder import Qwen3Config
from latentflow.models.flux2_native.transformer import KLEIN_4B, KLEIN_9B, Flux2Config


@dataclass(frozen=True)
class KleinVariant:
    name: str
    repo: str
    transformer_file: str
    transformer: Flux2Config
    text_encoder: Qwen3Config


FOUR_B = KleinVariant("FLUX.2-Klein-4B", "black-forest-labs/FLUX.2-klein-base-4B", "flux-2-klein-base-4b.safetensors",
                      KLEIN_4B, Qwen3Config())
NINE_B = KleinVariant("FLUX.2-Klein-9B", "black-forest-labs/FLUX.2-klein-base-9B", "flux-2-klein-base-9b.safetensors",
                      KLEIN_9B, Qwen3Config(hidden_size=4096, intermediate_size=12288))


def variant_for(params: dict[str, Any]) -> KleinVariant:
    """From a DiT node's architecture, or a text encoder node's explicit repository; 4B when neither says."""
    text = " ".join(str(params.get(key, "")) for key in ("architecture", "model_repo_or_path")).lower()
    return NINE_B if "9b" in text else FOUR_B
