"""MAGI-2 (482B MoE) W4A8 ConvRot LoRA training backend on LatentFlow's pure-PyTorch implementation.

Frozen W4A8 base weights stream layer-by-layer via ``PreadSafetensors`` (single-file or ``w4a8_sharded/``)
while trainable LoRA/DoRA/LyCORIS adapters remain resident on GPU with per-layer gradient checkpointing.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from latentflow.engine.audio import load_audio
from latentflow.engine.dataset_stream import IMAGE_EXTS
from latentflow.engine.video import load_clip
from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.entropack import EntroPackSlabReader, is_entropack_path
from latentflow.models.common.lora import inject_lora, matching_linears, save_lora
from latentflow.models.common.w4a8 import PreadSafetensors
from latentflow.models.magi2.transformer import Magi2Config, Magi2Transformer
from latentflow.models.magi2.weights import Magi2Files
from latentflow.training.backends.base import TrainingBackend

FPS = 12.5
SPACE_STRIDE = 16
TIME_STRIDE = 4
AUDIO_RATE = 44100
AUDIO_LATENT_DIM = 64
AUDIO_STEPS_PER_SECOND = 43.06640625  # 44100 / 1024

DEFAULT_TARGETS = (
    r"block\.layers\.\d+\.attn\.(linear_qkv|linear_proj)\.proj(_\d+)?",
    r"block\.layers\.\d+\.mlp\.(split_linear|merge_linear|shared_gate_up_proj|shared_down_proj|gate_up_proj|down_proj)\.proj(_\d+)?",
)


def _time_shift(sigma: float, shift: float) -> float:
    return (shift * sigma) / (1.0 + (shift - 1.0) * sigma) if shift != 1.0 else sigma


class Magi2Backend(TrainingBackend):
    name = "MAGI-2"
    size_multiple = SPACE_STRIDE
    supports_video = True
    owns_samples = True
    frame_multiple = TIME_STRIDE
    supports_assistant = False

    def __init__(self, dit_params: dict[str, Any], device: torch.device) -> None:
        super().__init__(dit_params, device)
        self.files = Magi2Files(dit_params)
        self.cfg: Magi2Config = self.files.config()
        self.vae = None
        self.text_encoder = None
        self.transformer: Magi2Transformer | None = None
        self.lora_targets: list[str] = []
        self._extra: torch.Tensor | None = None
        self.quantized_format: str = "w4a8"

    @staticmethod
    def fit_frames(count: int) -> int:
        return (max(count, 1) - 1) // TIME_STRIDE * TIME_STRIDE + 1

    def load_vae(self) -> None:
        # External Wan2.2 VAE + EAR_VAE encoders can be supplied via dit_params or pre-cached latents
        if self.params.get("video_vae") is not None:
            self.vae = self.params["video_vae"]

    def load_text_encoder(self) -> None:
        if self.params.get("text_encoder") is not None:
            self.text_encoder = self.params["text_encoder"]

    def release_text_encoder(self) -> None:
        self.text_encoder = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def encode_frames(self, frames: list[Image.Image]) -> torch.Tensor:
        if self.vae is None:
            raise RuntimeError(
                "MAGI-2 online video encoding requires a Wan2.2 VAE instance or pre-cached MAGI-2 latents "
                "(connect a Latent Cache pointing to encoded .safetensors latents)."
            )
        array = np.stack([np.asarray(f.convert("RGB"), dtype=np.float32) for f in frames]) / 127.5 - 1.0
        video = torch.from_numpy(array).permute(3, 0, 1, 2)[None].to(self.device, self.dtype)
        return self.vae.encode(video).to(self.dtype).cpu()

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        return self.encode_frames([image])

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> dict[str, torch.Tensor]:
        if self.text_encoder is None:
            raise RuntimeError(
                "MAGI-2 online prompt encoding requires Qwen3.5-27B W4A8 or pre-cached conditioning tensors "
                "(5120d features from layer 61)."
            )
        embeds = self.text_encoder.encode(prompt, [])
        return {"embeds": embeds.to(self.dtype).cpu()}

    @torch.no_grad()
    def encode_item(self, item: Any, caption: str) -> tuple[torch.Tensor, dict[str, Any], list, Image.Image]:
        if item.path.suffix.lower() in IMAGE_EXTS:
            raise RuntimeError(f"{self.name} trains on video clips; '{item.path.name}' is a picture.")
        frames = self.fit_frames(item.frames or 1)
        fps = item.fps or FPS
        clip = load_clip(item.path, item.bucket, frames, fps, item.start, item.video_transform())
        latent = self.encode_frames(clip)
        seconds = frames / fps
        audio_steps = max(1, round(seconds * AUDIO_STEPS_PER_SECOND))
        wave = None if item.muted else load_audio(item.audio_path or item.path, AUDIO_RATE, item.start, seconds)
        audio_clean = torch.zeros(audio_steps, AUDIO_LATENT_DIM, dtype=torch.float32)
        conditioning = {
            **self.encode_prompt(caption),
            "fps": fps,
            "audio": audio_clean,
            "audio_supervised": wave is not None and bool(self.params.get("supervise_audio", False)),
        }
        return latent, conditioning, [], clip[len(clip) // 2]

    def load_transformer(self, gradient_checkpointing: bool) -> None:
        self.cfg = self.files.config()
        model_path = self.params.get("model_path") or self.params.get("local_path")
        ram_cache_gb = float(self.params.get("ram_cache_gb", 0.0) or 0.0)
        quant_pref = str(self.params.get("quantization") or "").strip().lower()
        target_path = Path(str(model_path)).expanduser().resolve() if model_path else self.files.transformer_path()
        use_entropack = quant_pref == "entropack" or is_entropack_path(target_path)

        with torch.device("meta"):
            self.transformer = Magi2Transformer(self.cfg)
        if use_entropack:
            ep_reader = EntroPackSlabReader(target_path, self.device, ram_cache_gb=ram_cache_gb)
            self.transformer.attach_entropack_streamer(ep_reader, self.device)
            self.quantized_format = "entropack"
        else:
            reader = PreadSafetensors(target_path)
            self.transformer.attach_w4a8_streamer(reader, self.device, ram_cache_gb=ram_cache_gb)
            self.quantized_format = "w4a8"
        if model_path:
            # Materialize tiny non-layer head/embed projections on device
            for key in ("video_in", "video_out", "audio_in", "audio_out", "text_in"):
                mod = getattr(self.transformer, key)
                mod.to_empty(device=self.device)
                mod.reset_parameters()
            self.transformer.time_embed.to_empty(device=self.device)
            for layer in self.transformer.time_embed:
                if hasattr(layer, "reset_parameters"):
                    layer.reset_parameters()
        self.transformer.gradient_checkpointing = bool(gradient_checkpointing)

    def add_lora(
        self, rank: int, alpha: float, targets: str, adapter: AdapterSpec, block_filter: str = ""
    ) -> list[torch.nn.Parameter]:
        assert self.transformer is not None
        requested = [
            (t.strip() if "\\" in t else t.strip().replace(".", r"\."))
            for t in targets.split(",")
            if t.strip()
        ]
        usable = [t for t in requested if matching_linears(self.transformer, [t], block_filter=block_filter)]
        self.lora_targets = usable if requested and len(usable) == len(requested) else list(DEFAULT_TARGETS)
        return inject_lora(
            self.transformer,
            self.lora_targets,
            rank,
            alpha,
            adapter,
            device=self.device,
            block_filter=block_filter,
        )

    def predict(
        self, noisy: torch.Tensor, sigma: torch.Tensor, conditioning: dict[str, Any], references: list | None = None
    ) -> torch.Tensor:
        if references:
            raise RuntimeError("MAGI-2 reference conditioning during training is not wired yet.")
        assert self.transformer is not None
        raw_sigma = float(sigma.reshape(-1)[0])
        v_sigma = _time_shift(raw_sigma, self.cfg.video_shift)
        a_sigma = _time_shift(raw_sigma, self.cfg.audio_shift)

        b, _, t, _, _ = noisy.shape
        clean_audio = conditioning.get("audio")
        if clean_audio is None:
            a_steps = max(1, round((t * TIME_STRIDE) / conditioning.get("fps", FPS) * AUDIO_STEPS_PER_SECOND))
            clean_audio = torch.zeros(a_steps, self.cfg.audio_channels, device=self.device, dtype=self.dtype)
        else:
            clean_audio = clean_audio.to(self.device, self.dtype)
        a_noise = torch.randn_like(clean_audio)
        audio_noisy = ((1.0 - a_sigma) * clean_audio + a_sigma * a_noise).unsqueeze(0)

        text_embeds = conditioning["embeds"]
        if text_embeds.ndim == 2:
            text_embeds = text_embeds.unsqueeze(0)
        text_embeds = text_embeds.to(self.device, self.dtype)

        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            v_pred, a_pred = self.transformer(
                noisy.to(self.device, self.dtype),
                audio_noisy,
                text_embeds,
                torch.tensor([v_sigma], device=self.device),
                torch.tensor([a_sigma], device=self.device),
            )
        supervised = bool(conditioning.get("audio_supervised"))
        self._extra = F.mse_loss(a_pred[0].float(), (a_noise - clean_audio).float()) if supervised else None
        return v_pred

    def extra_loss(self) -> torch.Tensor | None:
        extra, self._extra = self._extra, None
        return extra

    def decode_latent(self, latent: torch.Tensor) -> Image.Image:
        raise RuntimeError("MAGI-2 validation previews use TurboVAED (bypass Validation Sampler during training).")

    def sample(
        self, conditioning: dict, negative: dict, width: int, height: int, steps: int, cfg: float, seed: int
    ) -> Image.Image:
        raise RuntimeError("MAGI-2 validation samples are not implemented yet: bypass Validation Sampler.")

    def save_lora(self, path: Path) -> None:
        assert self.transformer is not None
        save_lora(
            self.transformer,
            path,
            {
                "base_model": "MAGI-2",
                "quantized_base": "Alissonerdx/MAGI-2-ComfyUI",
                "quantized_format": self.quantized_format,
                "trainer": "LatentFlow",
            },
        )
