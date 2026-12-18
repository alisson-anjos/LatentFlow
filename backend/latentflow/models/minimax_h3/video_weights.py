"""Where the MiniMax-H3 video files come from."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from latentflow.models.common.convrot import int8_key, int8_markers, use_int8_layers
from latentflow.models.common.downloads import fetch_file
from latentflow.models.common.text_encoder_source import text_encoder_file
from latentflow.models.common.weights import build_and_load, load_vae, vae_weight_files
from latentflow.models.minimax_h3.audio_vae import AudioEncoder
from latentflow.models.minimax_h3.image_weights import TEXT_ENCODER
from latentflow.models.minimax_h3.text_encoder import H3TextEncoder, load_text_encoder
from latentflow.models.minimax_h3.video_transformer import VideoTransformer
from latentflow.models.minimax_h3.video_vae import VideoAutoEncoder

REPO = "Comfy-Org/MiniMax-H3"
ORIGINAL = "MiniMaxAI/MiniMax-H3"
_NATIVE = ("video_patch_proj.", "audio_patch_proj.", "final_layer.video_out.", "final_layer.audio_out.",
           "adaln_t_table", "adaln_proj.linear.", ".scale")


class H3VideoFiles:
    def __init__(self, dit_params: dict[str, Any], mode: str) -> None:
        self.vae_path = str(dit_params.get("sampling_vae_path") or "")
        self.params = dit_params
        self.mode = mode  # "fl2va" or "ref2va"
        self.local: Path | None = None
        if str(dit_params.get("model_source")) == "local_safetensors_or_folder":
            path = Path(str(dit_params.get("local_model_path", ""))).expanduser()
            if not path.is_file():
                raise RuntimeError(f"Local model file not found: {path}")
            self.local = path

    def transformer(self, device: torch.device, dtype: torch.dtype) -> VideoTransformer:
        """Loads the AdaLN-pruned checkpoints, int8 or bfloat16."""
        file = self.local or fetch_file(REPO, f"diffusion_models/minimax_h3_{self.mode}_pruned_int8_convrot.safetensors")
        prefixes = ("model.diffusion_model.", "diffusion_model.")
        markers = {key.removeprefix(prefixes[0]).removeprefix(prefixes[1]): group
                   for key, group in int8_markers([file]).items()}

        def convert(name: str, tensor: Tensor) -> tuple[str, Tensor]:
            return int8_key(name, markers), tensor

        return build_and_load(lambda: use_int8_layers(VideoTransformer(), markers), [file], device, dtype, prefixes=prefixes, convert=convert,
                              native=lambda n: any(part in n for part in _NATIVE), ignore_unused=("skip:", "rope."))

    def video_autoencoder(self, device: torch.device, dtype: torch.dtype) -> VideoAutoEncoder:
        return load_vae(VideoAutoEncoder, vae_weight_files(self.vae_path, lambda: [fetch_file(REPO, "vae/minimax_h3_video_vae_fp16.safetensors")]), device, dtype,
                              ignore_unused=("decoder.mask_token", "latents_"))

    def audio_encoder(self, device: torch.device) -> AudioEncoder:
        return build_and_load(AudioEncoder, [fetch_file(REPO, "vae/minimax_h3_audio_vae_fp32.safetensors")], device,
                              torch.float32, ignore_unused=("decoder.", "dec_in_proj.", "logs_proj."))

    def text_encoder(self, device: torch.device, dtype: torch.dtype) -> H3TextEncoder:
        folder = "Ref2VA" if self.mode == "ref2va" else "FL2VA"
        file = text_encoder_file(self.params, lambda: fetch_file(*TEXT_ENCODER))  # int8 or NVFP4 (ComfyUI files)
        return load_text_encoder(file, fetch_file(ORIGINAL, f"{folder}/processor/tokenizer.json"), device, dtype)
