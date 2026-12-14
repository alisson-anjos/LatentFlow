"""Where the LTX-2.5 files come from."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from latentflow.models.common.convrot import int8_key, int8_markers, use_int8_layers
from latentflow.models.common.downloads import fetch_file
from latentflow.models.common.weights import build_and_load, load_vae, vae_weight_files
from latentflow.models.ltx2.audio_vae import AudioEncoder
from latentflow.models.ltx2.connector import FeatureProjection
from latentflow.models.ltx2.gemma import MAX_TOKENS, GemmaTextModel
from latentflow.models.ltx2.transformer import LtxTransformer
from latentflow.models.ltx2.video_vae import VideoEncoder

REPO = "Lightricks/LTX-2.5"
TRANSFORMER = "diffusion_models/ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors"
TEXT_ENCODER = "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
VIDEO_VAE = "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
AUDIO_VAE = "vae/ltx-2.5-audio-vae-bf16.safetensors"


def _int8_model(factory, file: Path, device: torch.device, dtype: torch.dtype, prefix: str, native: tuple[str, ...],
                skipped: tuple[str, ...] = ()) -> nn.Module:
    """Build ``factory()`` from the tensors under ``prefix``, turning the marked layers into int8 ones."""
    if prefix == "model.diffusion_model.":
        from safetensors import safe_open

        with safe_open(str(file), framework="pt") as header:
            keys = header.keys()
        prefix = next((p for p in (prefix, "diffusion_model.") if any(k.startswith(p) for k in keys)), "")
    markers = {name.removeprefix(prefix): group for name, group in int8_markers([file]).items() if name.startswith(prefix)}

    def convert(name: str, tensor: Tensor) -> tuple[str, Tensor]:
        if not name.startswith(prefix):
            return f"skip:{name}", tensor
        return int8_key(name.removeprefix(prefix), markers), tensor

    return build_and_load(lambda: use_int8_layers(factory(), markers), [file], device, dtype, convert=convert,
                          native=lambda n: any(part in n for part in (*native, ".scale")), ignore_unused=("skip:", *skipped))


class LtxTextEncoder:
    """Gemma, its tokenizer and the projection of its layer outputs (all in one published file)."""

    def __init__(self, file: Path, device: torch.device, dtype: torch.dtype) -> None:
        from safetensors import safe_open
        from tokenizers import Tokenizer

        with safe_open(str(file), framework="pt") as handle:
            self.tokenizer = Tokenizer.from_buffer(bytes(handle.get_tensor("tokenizer_json").tolist()))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.model = _int8_model(GemmaTextModel, file, device, dtype, "model.", ())
        self.projection = _int8_model(FeatureProjection, file, device, dtype, "text_embedding_projection.", ())
        self.device = device

    def token_ids(self, prompt: str) -> list[int]:
        ids = self.tokenizer.encode(prompt.strip()).ids
        beginning = self.tokenizer.token_to_id("<bos>")
        if not ids or ids[0] != beginning:
            ids = [beginning, *ids]
        return ids[:MAX_TOKENS]

    @torch.no_grad()
    def encode(self, prompt: str) -> tuple[Tensor, Tensor]:
        """Projected features of the real tokens: video (1, tokens, 4096) and sound (1, tokens, 2048)."""
        ids = torch.tensor([self.token_ids(prompt)], device=self.device)
        return self.projection(self.model(ids))


class LtxFiles:
    def __init__(self, dit_params: dict[str, Any]) -> None:
        self.vae_path = str(dit_params.get("sampling_vae_path") or "")
        self.local: Path | None = None
        if str(dit_params.get("model_source")) == "local_safetensors_or_folder":
            path = Path(str(dit_params.get("local_model_path", ""))).expanduser()
            if not path.is_file():
                raise RuntimeError(f"Local model file not found: {path}")
            self.local = path

    def transformer(self, device: torch.device, dtype: torch.dtype) -> LtxTransformer:
        """The transformer with its two text connectors; int8 or bfloat16 checkpoints."""
        file = self.local or fetch_file(REPO, TRANSFORMER)
        return _int8_model(LtxTransformer, file, device, dtype, "model.diffusion_model.", ("scale_shift_table",))

    def text_encoder(self, device: torch.device, dtype: torch.dtype) -> LtxTextEncoder:
        return LtxTextEncoder(fetch_file(REPO, TEXT_ENCODER), device, dtype)

    def video_encoder(self, device: torch.device, dtype: torch.dtype) -> VideoEncoder:
        return load_vae(VideoEncoder, vae_weight_files(self.vae_path, lambda: [fetch_file(REPO, VIDEO_VAE)]), device, dtype, ignore_unused=("decoder.",))

    def audio_encoder(self, device: torch.device) -> AudioEncoder:
        def convert(name: str, tensor: Tensor) -> tuple[str, Tensor]:
            return (name.removeprefix("audio_vae.") if name.startswith("audio_vae.") else f"skip:{name}"), tensor

        return build_and_load(AudioEncoder, [fetch_file(REPO, AUDIO_VAE)], device, torch.float32, convert=convert,
                              ignore_unused=("skip:", "decoder."))
