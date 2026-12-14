"""Where the MOSS-Image files come from."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from latentflow.models.common.downloads import fetch_file, fetch_folder
from latentflow.models.common.weights import build_and_load, load_vae, vae_weight_files
from latentflow.models.flux2_native.autoencoder import WIDTHS, Flux2AutoEncoder
from latentflow.models.flux2_native.vae_keys import to_native
from latentflow.models.moss_image.text_encoder import Qwen35TextModel
from latentflow.models.moss_image.transformer import MossTransformer

REPO = "OpenMOSS-Team/MOSS-Image-SFT"
DECODER_WIDTHS = (96, 192, 384, 384)
TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
MAX_TOKENS = 1024


class MossFiles:
    def __init__(self, dit_params: dict[str, Any]) -> None:
        self.vae_path = str(dit_params.get("sampling_vae_path") or "")
        self.local: Path | None = None
        if str(dit_params.get("model_source")) == "local_safetensors_or_folder":
            path = Path(str(dit_params.get("local_model_path", ""))).expanduser()
            if not path.exists():
                raise RuntimeError(f"Local model path not found: {path}")
            self.local = path

    def transformer(self, device: torch.device, dtype: torch.dtype) -> MossTransformer:
        source = self.local or fetch_folder(REPO, ["transformer/*.safetensors"]) / "transformer"
        files = [source] if source.is_file() else sorted(source.glob("*.safetensors"))
        return build_and_load(MossTransformer, files, device, dtype, prefixes=("model.diffusion_model.", "diffusion_model."),
                              ignore_unused=("rope.",))

    def autoencoder(self, device: torch.device, dtype: torch.dtype) -> Flux2AutoEncoder:
        return load_vae(lambda: Flux2AutoEncoder(DECODER_WIDTHS), vae_weight_files(self.vae_path, lambda: [fetch_file(REPO, "vae/diffusion_pytorch_model.safetensors")]),
                              device, dtype, ignore_unused=("bn.num_batches_tracked",), convert=to_native)

    def text_encoder(self, device: torch.device, dtype: torch.dtype) -> Qwen35TextModel:
        folder = fetch_folder(REPO, ["text_encoder/*.safetensors"]) / "text_encoder"
        return build_and_load(Qwen35TextModel, sorted(folder.glob("*.safetensors")), device, dtype,
                              prefixes=("model.", "language_model."), ignore_unused=("visual.", "model.visual.", "lm_head.", "mtp"))

    def tokenizer(self):
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(fetch_file(REPO, "tokenizer/tokenizer.json")))
