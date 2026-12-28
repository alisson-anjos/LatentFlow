"""Where MAGI-2 W4A8 model files live in LatentFlow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from latentflow.models.magi2.transformer import Magi2Config

REPO = "Alissonerdx/MAGI-2-ComfyUI"
DEFAULT_TRANSFORMER = "magi2_w4a8_int.safetensors"
DEFAULT_TEXT_ENCODER = "qwen3.5_27b_w4a8_int.safetensors"
DEFAULT_AUDIO_STATS = "audio_latent_stats.safetensors"
DEFAULT_CONFIG = "magi2.json"


class Magi2Files:
    """Resolves MAGI-2 W4A8 transformer, Qwen3.5-27B W4A8, config, and codec paths."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params

    def transformer_path(self) -> Path:
        raw = str(self.params.get("model_path") or self.params.get("local_path") or "").strip()
        if raw:
            p = Path(raw).expanduser().resolve()
            if p.exists():
                return p
        try:
            from latentflow.core import model_file_map

            mapping = model_file_map.read_map().get(REPO, {})
            if DEFAULT_TRANSFORMER in mapping and Path(mapping[DEFAULT_TRANSFORMER]).exists():
                return Path(mapping[DEFAULT_TRANSFORMER])
        except Exception:
            pass
        raise FileNotFoundError(
            f"MAGI-2 W4A8 weights not found. Map '{REPO}/{DEFAULT_TRANSFORMER}' in Model Files "
            "or pass 'model_path' pointing to magi2_w4a8_int.safetensors or w4a8_sharded/."
        )

    def config(self) -> Magi2Config:
        raw_cfg = self.params.get("magi2_config")
        if isinstance(raw_cfg, Magi2Config):
            return raw_cfg
        if isinstance(raw_cfg, dict):
            return Magi2Config(**raw_cfg)
        cfg_path = self.params.get("config_path")
        if cfg_path and Path(str(cfg_path)).is_file():
            data = json.loads(Path(str(cfg_path)).read_text(encoding="utf-8"))
            arch = data.get("arch_config", data)
            moe = arch.get("moe_config", {})
            return Magi2Config(
                hidden_size=int(arch.get("hidden_size", 8192)),
                num_layers=int(arch.get("num_layers", 40)),
                num_heads_q=int(arch.get("num_heads_q", 64)),
                num_heads_kv=int(arch.get("num_heads_kv", 8)),
                head_dim=int(arch.get("head_dim", 128)),
                dense_intermediate_size=int(arch.get("intermediate_size", 32768)),
                num_moe_heads=int(moe.get("num_heads", 16)),
                num_experts=int(moe.get("num_experts", 256)),
                top_k=int(moe.get("top_k", 8)),
                expert_intermediate_size=int(moe.get("expert_intermediate_size", 512)),
                shared_intermediate_size=int(moe.get("shared_expert_intermediate_size", 2048)),
                modality_intermediate_size=int(moe.get("modality_specific_expert_intermediate_size", 2048)),
                route_scale=float(moe.get("route_scale", 1.0)),
            )
        return Magi2Config()
