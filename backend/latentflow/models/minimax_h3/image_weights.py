"""Where the MiniMax-H3-Image files come from."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from latentflow.models.common.convrot import int8_key, int8_markers, use_int8_layers
from latentflow.models.common.downloads import fetch_file
from latentflow.models.common.text_encoder_source import text_encoder_file
from latentflow.models.common.weights import build_and_load, load_vae, vae_weight_files
from latentflow.models.minimax_h3.image_transformer import ImageTransformer
from latentflow.models.minimax_h3.image_vae import ImageAutoEncoder
from latentflow.models.minimax_h3.text_encoder import H3TextEncoder, load_text_encoder

TRANSFORMER = ("Comfy-Org/MiniMax-H3-Image", "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors")
TEXT_ENCODER = ("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
ORIGINAL = "MiniMaxAI/MiniMax-H3-Image"
#: layers whose precision matters and which the release keeps in single precision
_NATIVE = ("video_patch_proj.", "final_layer.video_out.", "adaln_t_table", "adaln_proj.linear.", ".scale")


class H3ImageFiles:
    def __init__(self, dit_params: dict[str, Any]) -> None:
        self.vae_path = str(dit_params.get("sampling_vae_path") or "")
        self.params = dit_params
        self.local: Path | None = None
        if str(dit_params.get("model_source")) == "local_safetensors_or_folder":
            path = Path(str(dit_params.get("local_model_path", ""))).expanduser()
            if not path.is_file():
                raise RuntimeError(f"Local model file not found: {path}")
            self.local = path

    def transformer(self, device: torch.device, dtype: torch.dtype) -> ImageTransformer:
        """Loads the pruned checkpoints, int8 or bfloat16."""
        file = self.local or fetch_file(*TRANSFORMER)
        prefixes = ("model.diffusion_model.", "diffusion_model.")
        markers = {key.removeprefix(prefixes[0]).removeprefix(prefixes[1]): group
                   for key, group in int8_markers([file]).items()}

        def convert(name: str, tensor: Tensor) -> tuple[str, Tensor]:
            return int8_key(name, markers), tensor

        return build_and_load(lambda: use_int8_layers(ImageTransformer(), markers), [file], device, dtype, prefixes=prefixes, convert=convert,
                              native=lambda n: any(part in n for part in _NATIVE), ignore_unused=("skip:", "rope."))

    def autoencoder(self, device: torch.device) -> ImageAutoEncoder:
        """Always single precision: the pictures are decoded from it."""
        return load_vae(ImageAutoEncoder, vae_weight_files(self.vae_path, lambda: [fetch_file(ORIGINAL, "vae/diffusion_pytorch_model.safetensors")]), device,
                              torch.float32, ignore_unused=("decoder.mask_token",))

    def text_encoder(self, device: torch.device, dtype: torch.dtype) -> H3TextEncoder:
        file = text_encoder_file(self.params, lambda: fetch_file(*TEXT_ENCODER))  # int8 or NVFP4 (ComfyUI files)
        return load_text_encoder(file, fetch_file(ORIGINAL, "processor/tokenizer.json"), device, dtype)
