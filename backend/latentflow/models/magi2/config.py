"""Shape of MAGI-2 (defaults: the released 482B model, ``configs/magi2.json``)."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class Magi2Config:
    hidden_size: int = 6144
    num_layers: int = 40
    num_streams: int = 4  # residual streams of the hyper-connections
    num_heads_q: int = 64
    num_heads_kv: int = 8
    head_dim: int = 128
    # the first and last layers have a dense MLP and one weight per modality (video, audio, text) everywhere
    dense_first_layers: int = 2
    dense_last_layers: int = 2
    dense_intermediate_size: int = 16384
    # the other layers route every token to top_k of num_experts experts, in each of num_moe_heads heads
    num_moe_heads: int = 16
    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    routed_size: int = 8192  # width of the routed experts' input, over all heads
    expert_intermediate_size: int = 2048
    shared_intermediate_size: int = 2048
    modality_intermediate_size: int = 2048
    video_channels: int = 48
    audio_channels: int = 64
    text_dim: int = 5120
    # data layout and sampling
    time_channels: int = 64
    audio_latent_fps: float = 43.066
    time_pos_fps: float = 5.0
    video_stride: int = 4
    video_shift: float = 7.0
    audio_shift: float = 3.0

    def is_moe(self, layer: int) -> bool:
        return self.dense_first_layers <= layer < self.num_layers - self.dense_last_layers

    @classmethod
    def of(cls, values: dict) -> "Magi2Config":
        """From this class's own names, or from the released ``magi2.json``."""
        if "arch_config" not in values:
            known = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in values.items() if k in known})
        arch, run = values["arch_config"], values.get("evaluation_config", {})
        moe, data = arch.get("moe_config", {}), run.get("data_proxy_config", {})
        routed = moe.get("moe_layers", list(range(2, 38)))
        found = {
            "hidden_size": arch.get("hidden_size"), "num_layers": arch.get("num_layers"),
            "num_streams": arch.get("mhc_config", {}).get("num_stream"),
            "num_heads_q": arch.get("num_heads_q"), "num_heads_kv": arch.get("num_heads_kv"), "head_dim": arch.get("head_dim"),
            "dense_first_layers": min(routed), "dense_last_layers": arch.get("num_layers", 40) - 1 - max(routed),
            "dense_intermediate_size": arch.get("intermediate_size"),
            "num_moe_heads": moe.get("num_heads"), "num_experts": moe.get("num_experts"), "top_k": moe.get("top_k"),
            "route_scale": moe.get("route_scale"),
            "routed_size": moe.get("split_merge_intermediate_size") or arch.get("hidden_size"),
            "expert_intermediate_size": moe.get("expert_intermediate_size"),
            "shared_intermediate_size": moe.get("shared_expert_intermediate_size"),
            "modality_intermediate_size": moe.get("modality_specific_expert_intermediate_size"),
            "video_channels": arch.get("video_in_channels"), "audio_channels": arch.get("audio_in_channels"),
            "text_dim": arch.get("text_in_channels"), "time_channels": data.get("time_channel_dim"),
            "audio_latent_fps": data.get("audio_latent_fps"), "time_pos_fps": data.get("time_pos_fps"),
            "video_stride": (run.get("vae_stride") or [None])[0],
            "video_shift": run.get("shift"), "audio_shift": run.get("audio_shift"),
        }
        return cls(**{k: v for k, v in found.items() if v is not None})

    @classmethod
    def read(cls, path: str | Path) -> "Magi2Config":
        return cls.of(json.loads(Path(path).read_text(encoding="utf-8")))
