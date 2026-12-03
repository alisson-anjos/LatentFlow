"""Shapes, read from the checkpoint's ``config.json`` so every size of the family loads."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

IMAGE_TOKEN = 151655
VISION_START, VISION_END = 151652, 151653
END_TOKENS = (151645, 151643)


@dataclass(frozen=True)
class TextConfig:
    vocab_size: int = 151936
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_layers: int = 36
    num_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    rope_theta: float = 5_000_000.0
    mrope_section: tuple[int, int, int] = (24, 20, 20)
    rms_eps: float = 1e-6


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int = 1024
    intermediate_size: int = 4096
    depth: int = 24
    num_heads: int = 16
    out_hidden_size: int = 2560
    patch_size: int = 16
    temporal_patch_size: int = 2
    merge_size: int = 2
    positions: int = 2304
    deepstack: tuple[int, ...] = (5, 11, 17)
    rope_theta: float = 10_000.0


def read_config(path: Path) -> tuple[TextConfig, VisionConfig]:
    data = json.loads(Path(path).read_text())
    t, v = data["text_config"], data["vision_config"]
    scaling = t.get("rope_scaling") or t.get("rope_parameters") or {}
    text = TextConfig(
        vocab_size=t["vocab_size"], hidden_size=t["hidden_size"], intermediate_size=t["intermediate_size"],
        num_layers=t["num_hidden_layers"], num_heads=t["num_attention_heads"], num_kv_heads=t["num_key_value_heads"],
        head_dim=t.get("head_dim", t["hidden_size"] // t["num_attention_heads"]),
        rope_theta=float(t.get("rope_theta") or scaling.get("rope_theta", 5_000_000.0)),
        mrope_section=tuple(scaling.get("mrope_section", (24, 20, 20))), rms_eps=t.get("rms_norm_eps", 1e-6))
    vision = VisionConfig(
        hidden_size=v["hidden_size"], intermediate_size=v["intermediate_size"], depth=v["depth"], num_heads=v["num_heads"],
        out_hidden_size=v["out_hidden_size"], patch_size=v["patch_size"], temporal_patch_size=v["temporal_patch_size"],
        merge_size=v["spatial_merge_size"], positions=v["num_position_embeddings"],
        deepstack=tuple(v["deepstack_visual_indexes"]))
    return text, vision
