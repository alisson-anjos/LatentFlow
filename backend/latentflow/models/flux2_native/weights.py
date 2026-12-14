"""Where the FLUX.2 Klein files come from and how they become modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from latentflow.models.common.downloads import fetch_file, fetch_folder
from latentflow.models.common.comfy_files import ComfyFile
from latentflow.models.common.convrot import int8_key, int8_markers, use_int8_layers
from latentflow.models.common.weights import build_and_load, load_vae, vae_weight_files
from latentflow.models.flux2_native.autoencoder import Flux2AutoEncoder
from latentflow.models.flux2_native.text_encoder import OUTPUT_LAYERS, Qwen3TextEncoder
from latentflow.models.flux2_native.tokenizer import Qwen3Tokenizer
from latentflow.models.flux2_native.transformer import Flux2Transformer
from latentflow.models.flux2_native.variants import variant_for
from latentflow.models.flux2_native.vae_keys import to_native

# the autoencoder file uses other tensor names, converted by vae_keys
VAE_REPO, VAE_FILE = "Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors"
PROJECT_ROOT = Path(__file__).resolve().parents[4]


class Flux2Files:
    def __init__(self, dit_params: dict[str, Any]) -> None:
        self.vae_path = str(dit_params.get("sampling_vae_path") or "")
        self.variant = variant_for(dit_params)
        self.local_transformer: Path | None = None
        if str(dit_params.get("model_source")) == "local_safetensors_or_folder":
            path = Path(str(dit_params.get("local_model_path", ""))).expanduser()
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            if not path.is_file():
                raise RuntimeError(f"Local model file not found: {path}")
            self.local_transformer = path

    def transformer(self, device: torch.device, dtype: torch.dtype) -> Flux2Transformer:
        file = self.local_transformer or fetch_file(self.variant.repo, self.variant.transformer_file)
        prefixes = ("model.diffusion_model.", "diffusion_model.")
        formats = {d["format"] for d in ComfyFile(file).formats.values()}
        stored = int8_markers([file]) if formats == {"int8_tensorwise"} else {}  # int8 stays int8 in memory
        markers = {name.removeprefix(prefixes[0]).removeprefix(prefixes[1]): group for name, group in stored.items()}
        if not markers:
            return build_and_load(lambda: Flux2Transformer(self.variant.transformer), [file], device, dtype, prefixes=prefixes)

        def convert(name: str, tensor):  # a file converted to ComfyUI int8
            return int8_key(name.removeprefix(prefixes[0]).removeprefix(prefixes[1]), markers), tensor

        return build_and_load(lambda: use_int8_layers(Flux2Transformer(self.variant.transformer), markers), [file], device, dtype,
                              convert=convert, native=lambda n: n.endswith(".scale"), ignore_unused=("skip:",))

    def autoencoder(self, device: torch.device, dtype: torch.dtype) -> Flux2AutoEncoder:
        return load_vae(Flux2AutoEncoder, vae_weight_files(self.vae_path, lambda: [fetch_file(VAE_REPO, VAE_FILE)]), device, dtype,
                              ignore_unused=("bn.num_batches_tracked",), convert=to_native)

    def text_encoder(self, device: torch.device, dtype: torch.dtype) -> Qwen3TextEncoder:
        folder = fetch_folder(self.variant.repo, ["text_encoder/*.safetensors"]) / "text_encoder"
        config, used = self.variant.text_encoder, max(OUTPUT_LAYERS)
        unused = tuple(f"layers.{i}." for i in range(used, config.num_layers))  # never needed
        return build_and_load(lambda: Qwen3TextEncoder(config), sorted(folder.glob("*.safetensors")), device, dtype,
                              prefixes=("model.",), ignore_unused=unused + ("norm.", "lm_head."))

    def tokenizer(self) -> Qwen3Tokenizer:
        return Qwen3Tokenizer(fetch_file(self.variant.repo, "tokenizer/tokenizer.json"))
