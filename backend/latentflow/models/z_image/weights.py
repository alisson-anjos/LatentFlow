"""Where Z-Image / Z-Image-Turbo files come from (HF diffusers layout or ComfyUI single files)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from latentflow.models.common.downloads import fetch_file, fetch_folder
from latentflow.models.common.weights import build_and_load, vae_weight_files
from latentflow.models.flux2_native.vae_keys import to_native
from latentflow.models.qwen_text.encoder import PRECISIONS, TextFeatureEncoder, build_language_model, config_from
from latentflow.models.z_image.autoencoder import Flux1AutoEncoder
from latentflow.models.z_image.transformer import ZImageTransformer, convert_comfy_state_dict

REPO_TURBO = "Tongyi-MAI/Z-Image-Turbo"
REPO_BASE = "Tongyi-MAI/Z-Image"
TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
MAX_TOKENS = 512


def _repo_for(dit_params: dict[str, Any]) -> str:
    arch = str(dit_params.get("architecture") or "").lower()
    if "turbo" in arch:
        return REPO_TURBO
    if arch == "z-image":
        return REPO_BASE
    return REPO_TURBO


class ZImageFiles:
    def __init__(self, dit_params: dict[str, Any]) -> None:
        self.repo = _repo_for(dit_params)
        self.vae_path = str(dit_params.get("sampling_vae_path") or "")
        self.te_precision = str(dit_params.get("text_encoder_precision") or "")
        self.local: Path | None = None
        if str(dit_params.get("model_source")) == "local_safetensors_or_folder":
            path = Path(str(dit_params.get("local_model_path", ""))).expanduser()
            if not path.exists():
                raise RuntimeError(f"Local model path not found: {path}")
            self.local = path

    def transformer(self, device: torch.device, dtype: torch.dtype) -> ZImageTransformer:
        source = self.local or fetch_folder(self.repo, ["transformer/*.safetensors"]) / "transformer"
        files = [source] if source.is_file() else sorted(source.glob("*.safetensors"))
        return build_and_load(
            ZImageTransformer,
            files,
            device,
            dtype,
            prefixes=("model.diffusion_model.", "diffusion_model.", "transformer."),
            convert=convert_comfy_state_dict,
        )

    def autoencoder(self, device: torch.device, dtype: torch.dtype) -> Flux1AutoEncoder:
        return build_and_load(
            Flux1AutoEncoder,
            vae_weight_files(self.vae_path, lambda: [fetch_file(self.repo, "vae/diffusion_pytorch_model.safetensors")]),
            device,
            dtype,
            convert=to_native,
        )

    def text_encoder(self, device: torch.device, dtype: torch.dtype) -> TextFeatureEncoder:
        from tokenizers import Tokenizer

        cfg_path = fetch_file(self.repo, "text_encoder/config.json")
        cfg, prefixes = config_from(json.loads(cfg_path.read_text(encoding="utf-8")))
        folder = fetch_folder(self.repo, ["text_encoder/*.safetensors"]) / "text_encoder"
        quant = PRECISIONS.get(self.te_precision.lower(), None)
        model = build_language_model(cfg, sorted(folder.glob("*.safetensors")), prefixes, device, dtype, quant)
        tok = Tokenizer.from_file(str(fetch_file(self.repo, "tokenizer/tokenizer.json")))
        return TextFeatureEncoder(model, tok, device)
