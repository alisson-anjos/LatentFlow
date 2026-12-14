"""Where the Qwen-Image 2.1 files come from."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from latentflow.models.common.downloads import fetch_folder
from latentflow.models.common.weights import build_and_load, load_vae, vae_weight_files
from latentflow.models.qwen3_vl.config import read_config
from latentflow.models.qwen3_vl.model import Qwen3VL
from latentflow.models.qwen3_vl.tokenizer import QwenVLTokenizer
from latentflow.models.qwen_image21.autoencoder import QwenImage21AutoEncoder
from latentflow.models.qwen_image21.vae_keys import vae_tensor
from latentflow.models.qwen_image21.transformer import QwenImage21Transformer
from latentflow.models.qwen3_vl.weights import single_file_names

REPO = "Qwen/Qwen-Image-2.1"


def split_fused_mlp(name: str, tensor):
    """ComfyUI files store the two input matrices of each SwiGLU as one ``gate_up``, gate rows first."""
    if not name.endswith(".gate_up.weight"):
        return name, tensor
    stem = name.removesuffix("gate_up.weight")
    gate, up = tensor.chunk(2, dim=0)
    return [f"{stem}gate_layer.weight", f"{stem}proj.weight"], [gate.contiguous(), up.contiguous()]


class QwenImage21Files:
    """``model_source: local_safetensors_or_folder`` may point at a transformer file or folder; the encoders
    always come from the model repository."""

    def __init__(self, dit_params: dict[str, Any]) -> None:
        self.vae_path = str(dit_params.get("sampling_vae_path") or "")
        self.local: Path | None = None
        if str(dit_params.get("model_source")) == "local_safetensors_or_folder":
            path = Path(str(dit_params.get("local_model_path", ""))).expanduser()
            if not path.exists():
                raise RuntimeError(f"Local model path not found: {path}")
            self.local = path

    def transformer(self, device: torch.device, dtype: torch.dtype) -> QwenImage21Transformer:
        source = self.local or fetch_folder(REPO, ["transformer/*.safetensors"]) / "transformer"
        files = [source] if source.is_file() else sorted(source.glob("*.safetensors"))
        return build_and_load(QwenImage21Transformer, files, device, dtype, prefixes=("model.diffusion_model.", "diffusion_model."),
                              convert=split_fused_mlp)

    def autoencoder(self, device: torch.device, dtype: torch.dtype) -> QwenImage21AutoEncoder:
        def default_files():
            return sorted((fetch_folder(REPO, ["vae/*.safetensors"]) / "vae").glob("*.safetensors"))

        return load_vae(QwenImage21AutoEncoder, vae_weight_files(self.vae_path, default_files), device, dtype, convert=vae_tensor)

    def text_encoder(self, device: torch.device, dtype: torch.dtype) -> Qwen3VL:
        root = fetch_folder(REPO, ["text_encoder/*", "processor/tokenizer.json"])
        text, vision = read_config(root / "text_encoder" / "config.json")
        model = build_and_load(lambda: Qwen3VL(text, vision), sorted((root / "text_encoder").glob("*.safetensors")), device,
                               dtype, prefixes=("model.",), ignore_unused=("lm_head.",), convert=single_file_names)
        return model.attach(QwenVLTokenizer(root / "processor" / "tokenizer.json"))

