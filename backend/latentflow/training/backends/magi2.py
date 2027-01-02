"""MAGI-2 (482B mixture of experts, video and sound): LoRA training and few-step distillation.

The frozen weights (W4A8, QTIP or EntroPack) are read one layer at a time; the adapters stay on the GPU. LoRA files are
written as the MAGI-2 ComfyUI node reads them.
"""

from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from latentflow.engine.audio import load_audio
from latentflow.engine.data_pipeline import probe_video
from latentflow.engine.dataset_stream import IMAGE_EXTS
from latentflow.engine.video import load_clip
from latentflow.models.common.adapters import AdapterSpec, LoRALinear
from latentflow.models.common.lora import inject_lora, matching_linears
from latentflow.models.magi2 import Magi2Config, Magi2Transformer, lora_file
from latentflow.models.magi2.sequence import latent_lengths, sound_rows
from latentflow.models.magi2.sound_vae import HOP, RATE, load_sound_encoder
from latentflow.models.magi2.video_vae import load_video_encoder
from latentflow.models.magi2.weights import REPO, Magi2Files, open_weights
from latentflow.training.backends.base import TrainingBackend
from latentflow.training.dmd2.settings import Clip, Stream

FPS = 12.5
#: the frame rates that MAGI-2 was made for; clips at another rate are read at the nearest of these
FRAME_RATES = (12.5, 25.0)
SPACE_STRIDE = 16
TIME_STRIDE = 4

#: what the published distill LoRAs train: the attention and the expert that every token shares, in the 36 layers with
#: routed experts. A LoRA on the first and last two layers leaves stains in the picture
DEFAULT_TARGETS = (
    r"attention\.(linear_qkv|linear_proj)\.proj",
    r"mlp\.(shared_gate_up_proj|shared_down_proj)\.proj",
)
#: layers before the routed experts: training them needs the gradient of the experts
BEFORE_EXPERTS = ("split_linear", "merge_linear")
#: listed by workflows of earlier LatentFlow versions; these layers are not trained
NOT_TRAINED = ("video_in", "video_out", "audio_in", "audio_out", "text_in")


class Magi2Backend(TrainingBackend):
    name = "MAGI-2"
    size_multiple = SPACE_STRIDE
    supports_video = True
    owns_samples = True
    frame_multiple = TIME_STRIDE
    supports_assistant = False
    supports_few_step = True
    # the latents and captions are the same for every version of the model
    params_without_encoding = frozenset({"model_source", "local_model_path", "magi2_version", "quantization", "ram_cache_gb", "vram_cache_gb"})

    def __init__(self, dit_params: dict[str, Any], device: torch.device) -> None:
        super().__init__(dit_params, device)
        self.files = Magi2Files(dit_params)
        self.cfg: Magi2Config = self.files.config()
        self.vae = self.sound = self.text_encoder = None
        self._captions: list[str] = []
        self._encoded: dict[str, torch.Tensor] = {}
        self._extra: torch.Tensor | None = None
        self.transformer: Magi2Transformer | None = None
        self.lora_targets: list[str] = []
        self.adapter_size = (0, 0.0)
        self.quantized_format = ""

    @staticmethod
    def fit_frames(count: int) -> int:
        return (max(count, 1) - 1) // TIME_STRIDE * TIME_STRIDE + 1

    # --- encoders ---
    def load_vae(self) -> None:
        video, sound, scale = self.files.encoder_paths()
        self.vae = load_video_encoder(video, self.device, torch.float32)
        self.sound = load_sound_encoder(sound, scale, self.device)

    def release_vae(self) -> None:
        self.vae = self.sound = None
        self._empty()

    @staticmethod
    def _empty() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def encode_frames(self, frames: list[Image.Image]) -> torch.Tensor:
        array = np.stack([np.asarray(f.convert("RGB"), dtype=np.float32) for f in frames]) / 127.5 - 1.0
        return self.vae(torch.from_numpy(array).permute(3, 0, 1, 2)[None].to(self.device)).cpu()

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        return self.encode_frames([image])

    @torch.no_grad()
    def _encode_sound(self, item: Any, frames: int, fps: float) -> torch.Tensor | None:
        """The sound under the clip. None without a sound track: the clip then trains the picture alone."""
        samples = sound_rows(frames, fps) * HOP
        wave = None if item.muted else load_audio(item.audio_path or item.path, RATE, item.start, samples / RATE)
        return None if wave is None else self.sound(F.pad(wave, (0, samples - wave.shape[1])).to(self.device)).cpu()

    def encode_item(self, item: Any, caption: str) -> tuple[torch.Tensor, dict[str, Any], list, Image.Image]:
        if item.guides:
            raise RuntimeError("MAGI-2 trains without guide or reference media for now: set Guide Mode to 'none' on the Dataset Loader.")
        if item.path.suffix.lower() in IMAGE_EXTS:
            with Image.open(item.path) as source:
                picture = item.video_transform()(ImageOps.exif_transpose(source).convert("RGB"))
            clip, fps, sound = [ImageOps.fit(picture, item.bucket, method=Image.Resampling.LANCZOS)], FPS, None
        else:
            fps = min(FRAME_RATES, key=lambda rate: abs(rate - (item.fps or FPS)))
            _, _, count, source_fps = probe_video(item.path)
            # a short clip gives fewer frames, and not its last picture again and again
            lasts = int((count / source_fps - item.start) * fps + 1e-3)
            frames = self.fit_frames(min(item.frames or 1, max(lasts, 1)))
            clip = load_clip(item.path, item.bucket, frames, fps, item.start, item.video_transform())
            sound = self._encode_sound(item, frames, fps) if frames > 1 else None
        conditioning = {**self.encode_prompt(caption), "fps": fps}
        if sound is not None:
            conditioning["audio"] = sound
        return self.encode_frames(clip), conditioning, [], clip[len(clip) // 2]

    def load_text_encoder(self) -> None:
        from latentflow.models.magi2.text_encoder import Magi2TextEncoder, text_encoder_path

        self.text_encoder = Magi2TextEncoder(text_encoder_path(self.params), self.device)

    def release_text_encoder(self) -> None:
        if self.text_encoder is not None:
            self.text_encoder.close()
        self.text_encoder = None
        self._captions, self._encoded = [], {}
        self.release_vae()

    def expect_captions(self, captions: list[str]) -> None:
        self._captions = list(dict.fromkeys(captions))

    def encode_prompts(self, prompts: list[str], progress: Callable[[int, int], None]) -> list[dict[str, torch.Tensor]]:
        """All prompts together: the 27B text encoder is read from the disk once."""
        return [{"embeds": embeds} for embeds in self.text_encoder.encode(prompts, progress)]

    def encode_prompt(self, prompt: str) -> dict[str, torch.Tensor]:
        """The first caption that is missing brings all the expected ones along, in the same pass over the file."""
        if prompt not in self._encoded:
            together = list(dict.fromkeys([prompt, *(c for c in self._captions if c.strip() and c not in self._encoded)]))
            for text, found in zip(together, self.encode_prompts(together, lambda done, total: None)):
                self._encoded[text] = found["embeds"]
        return {"embeds": self._encoded[prompt]}

    # --- model ---
    def load_transformer(self, gradient_checkpointing: bool) -> None:
        self.cfg = self.files.config()
        weights = self.params.get("magi2_weights")  # tests hand them over directly
        if weights is None:
            weights = open_weights(
                self.files.transformer_path(),
                self.cfg,
                self.device,
                float(self.params.get("ram_cache_gb") or 0.0),
                float(self.params.get("vram_cache_gb") or 0.0),
            )
        with torch.device("meta"):
            self.transformer = Magi2Transformer(self.cfg)
        self.transformer.attach(weights, self.device)
        self.quantized_format = getattr(weights, "kind", "")

    def add_lora(self, rank: int, alpha: float, targets: str, adapter: AdapterSpec, block_filter: str = "") -> list[torch.nn.Parameter]:
        assert self.transformer is not None
        if adapter.kind != "LoRA" or adapter.decomposed:
            raise RuntimeError("MAGI-2 trains plain LoRA only (no DoRA, LoHa, LoKr and others): its weights are read one "
                               "layer at a time and the ComfyUI node reads LoRA files only.")
        requested = [t.strip() if "\\" in t else t.strip().replace(".", r"\.") for t in targets.split(",") if t.strip()]
        # earlier versions called the attention 'attn'
        requested = [re.sub(r"\battn\b", "attention", t) for t in requested if t not in NOT_TRAINED]

        def found(pattern: str) -> bool:
            return bool(matching_linears(self.transformer, [pattern], block_filter=block_filter))

        # 'attention.linear_qkv' means the layer whether it has one weight or one per modality
        requested = [t if found(t) else rf"(?:{t})\.proj(_\d)?" for t in requested]
        missing = [t for t in requested if not found(t)]
        if missing:
            raise RuntimeError(f"Target Modules: MAGI-2 has no layer called '{missing[0]}' in the chosen blocks. Layers are named "
                               "attention.linear_qkv, attention.linear_proj, mlp.shared_gate_up_proj, mlp.shared_down_proj, "
                               "mlp.modality_gate_up_proj, mlp.modality_down_proj, mlp.split_linear, mlp.merge_linear.")
        self.lora_targets = requested or list(DEFAULT_TARGETS)
        self.adapter_size = (rank, alpha)
        trainable = inject_lora(self.transformer, self.lora_targets, rank, alpha, adapter, device=self.device, block_filter=block_filter)
        self.transformer.routed_gradient = any(isinstance(m, LoRALinear) and any(part in name for part in BEFORE_EXPERTS)
                                               for name, m in self.transformer.named_modules())
        return trainable

    def save_lora(self, path: Path) -> None:
        rank, alpha = self.adapter_size
        about = {"base_model": "MAGI-2", "quantized_base": REPO, "quantized_format": self.quantized_format, "trainer": "LatentFlow"}
        lora_file.save(self.transformer, path, rank, alpha, {**about, **getattr(self.transformer, "_latentflow_metadata", {})})

    def load_lora(self, path: Path, resize: bool = False) -> tuple[int, int]:
        return lora_file.load(self.transformer, path)[0], 0

    # --- few-step distillation ---
    def few_step_streams(self) -> tuple[Stream, ...]:
        return Stream("video", self.cfg.video_shift), Stream("sound", self.cfg.audio_shift, is_sound=True)

    def few_step_clip(self, clip: Clip) -> Clip:
        width, height = (max(1, round(size / SPACE_STRIDE)) * SPACE_STRIDE for size in (clip.width, clip.height))
        return Clip(width, height, clip.seconds, clip.fps, clip.weight)

    def _clip_shape(self, clip: Clip) -> tuple[tuple[int, int, int], int]:
        frames, rows = latent_lengths(self.cfg, clip.seconds, clip.fps)
        return (frames, clip.height // SPACE_STRIDE, clip.width // SPACE_STRIDE), rows

    def few_step_noise(self, clip: Clip) -> list[torch.Tensor]:
        grid, rows = self._clip_shape(clip)
        return [torch.randn(self.cfg.video_channels, *grid, device=self.device), torch.randn(rows, self.cfg.audio_channels, device=self.device)]

    def few_step_predict(self, noisy: list[torch.Tensor], times: list[float], conditioning: dict[str, torch.Tensor], clip: Clip) -> list[torch.Tensor]:
        return list(self.transformer(noisy[0], noisy[1], conditioning["embeds"].to(self.device), times[0], times[1], clip.fps))

    def few_step_video_feature_dim(self) -> int:
        return int(self.cfg.hidden_size * self.cfg.num_streams)

    def few_step_predict_with_video_features(
        self,
        noisy: list[torch.Tensor],
        times: list[float],
        conditioning: dict[str, torch.Tensor],
        clip: Clip,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        vid, aud, feat = self.transformer(
            noisy[0], noisy[1], conditioning["embeds"].to(self.device), times[0], times[1], clip.fps,
            return_video_features=True,
        )
        return [vid, aud], feat

    def few_step_video_features(self, noisy: list[torch.Tensor], times: list[float], conditioning: dict[str, torch.Tensor],
                                clip: Clip) -> torch.Tensor:
        """The features alone: the second half of the model does not run."""
        return self.transformer(noisy[0], noisy[1], conditioning["embeds"].to(self.device), times[0], times[1], clip.fps,
                                features_only=True)

    # --- one prediction ---
    def predict(self, noisy: torch.Tensor, sigma: torch.Tensor, conditioning: dict[str, Any], references: list | None = None) -> torch.Tensor:
        """Velocity of the picture at noise level ``sigma``. The sound is at the same step of its own noise schedule."""
        if references:
            raise RuntimeError("MAGI-2 references are not available in training yet.")
        video, sound = self.few_step_streams()
        level = float(sigma.reshape(-1)[0])
        sound_level = sound.level(video.position(level))
        clean = conditioning.get("audio")
        rows = torch.zeros(0, self.cfg.audio_channels, device=self.device) if clean is None else clean.to(self.device).float()
        noise = torch.randn_like(rows)
        out, heard = self.transformer(noisy[0].to(self.device).float(), (1.0 - sound_level) * rows + sound_level * noise,
                                      conditioning["embeds"].to(self.device), level, sound_level, float(conditioning.get("fps", FPS)))
        self._extra = None if clean is None else F.mse_loss(heard.float(), noise - rows)
        return out[None]

    def extra_loss(self) -> torch.Tensor | None:
        extra, self._extra = self._extra, None
        return extra

    def decode_latent(self, latent: torch.Tensor) -> Image.Image:
        raise RuntimeError("LatentFlow cannot show MAGI-2 videos yet. Load the saved LoRA in the MAGI-2 ComfyUI node to see them.")

    def sample(self, conditioning: dict, negative: dict, width: int, height: int, steps: int, cfg: float, seed: int) -> Image.Image:
        raise RuntimeError("LatentFlow cannot generate MAGI-2 samples yet: bypass the Validation Sampler and load the saved "
                           "LoRA in the MAGI-2 ComfyUI node.")
