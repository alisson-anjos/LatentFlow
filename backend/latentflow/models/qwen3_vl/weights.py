"""Downloading and building a Qwen3-VL checkpoint."""

from __future__ import annotations

from pathlib import Path

import torch

from latentflow.models.common.downloads import fetch_file, fetch_folder
from latentflow.models.common.weights import build_and_load, vision_weight_files
from latentflow.models.qwen3_vl.config import read_config
from latentflow.models.qwen3_vl.model import Qwen3VL
from latentflow.models.qwen3_vl.tokenizer import QwenVLTokenizer

DEFAULT_REPO = "Qwen/Qwen3-VL-4B-Instruct"


def load_vision_tower(source: str, device: torch.device, dtype: torch.dtype):
    """Load only the native visual encoder; language weights are never materialized."""
    from latentflow.models.qwen3_vl.vision import VisionTower

    folder = Path(source).expanduser()
    config_path = folder / "config.json" if folder.is_dir() else fetch_file(source, "config.json")
    _, config = read_config(config_path)
    return build_and_load(lambda: VisionTower(config), vision_weight_files(source), device, dtype,
                          prefixes=("model.visual.", "visual."),
                          ignore_unused=("model.language_model.", "language_model.", "model.layers.",
                                         "model.embed_tokens.", "model.norm.", "lm_head."))


def single_file_names(name: str, tensor):
    """ComfyUI single file encoders keep the language model's tensors without the ``language_model`` level."""
    if name.startswith(("layers.", "embed_tokens.", "norm.")):
        name = f"language_model.{name}"
    return name, tensor


def load_qwen3_vl(source: str, device: torch.device, dtype: torch.dtype) -> Qwen3VL:
    """``source`` is a Hugging Face repository id or a local folder with the same files."""
    folder = Path(source).expanduser()
    if not folder.is_dir():
        folder = fetch_folder(source or DEFAULT_REPO, ["*.safetensors", "config.json", "tokenizer.json"])
    text, vision = read_config(folder / "config.json")
    model = build_and_load(lambda: Qwen3VL(text, vision), sorted(folder.glob("*.safetensors")), device, dtype,
                           prefixes=("model.",), ignore_unused=("lm_head.",), convert=single_file_names)
    return model.attach(QwenVLTokenizer(folder / "tokenizer.json"))
