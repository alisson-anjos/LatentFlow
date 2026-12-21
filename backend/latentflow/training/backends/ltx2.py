"""LTX-2.5 text to video + audio training on LatentFlow's own implementation. The first frame is marked as a key
frame; the sound track is supervised when the clip has one. Video samples need the LTX decoder, which is not
implemented, so validation sampling is refused."""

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
from latentflow.models.common.lora import inject_lora, matching_linears, save_lora
from latentflow.models.ltx2.audio_vae import log_mel
from latentflow.models.ltx2.positions import (
    AUDIO_RATE, AUDIO_STEPS_PER_SECOND, SPACE_STRIDE, TIME_STRIDE, audio_positions, video_positions)
from latentflow.models.ltx2.weights import LtxFiles
from latentflow.training.backends.base import TrainingBackend
from latentflow.training.memory import apply_memory_plan, memory_plan_from

FPS = 24.0
#: tokens of context the connectors produce for every prompt
CONTEXT_TOKENS = 1024
DEFAULT_TARGETS = (r"transformer_blocks\.\d+\.\w*attn\w*\.(to_q|to_k|to_v|to_out\.0)",
                   r"transformer_blocks\.\d+\.(ff|audio_ff)\.net\.(0\.proj|2)")


class Ltx2Backend(TrainingBackend):
    name = "LTX-2.5"
    size_multiple = SPACE_STRIDE
    supports_video = True
    owns_samples = True
    supports_block_parallel = True

    def __init__(self, dit_params: dict[str, Any], device: torch.device) -> None:
        super().__init__(dit_params, device)
        self.files = LtxFiles(dit_params)
        self.vae = self.audio = self.text_encoder = self.transformer = None
        self.lora_targets: list[str] = []
        self._extra: torch.Tensor | None = None

    @staticmethod
    def fit_frames(count: int) -> int:
        return (max(count, 1) - 1) // TIME_STRIDE * TIME_STRIDE + 1

    def load_vae(self) -> None:
        self.vae = self.files.video_encoder(self.device, self.dtype)
        self.audio = self.files.audio_encoder(self.device)

    def load_text_encoder(self) -> None:
        self.text_encoder = self.files.text_encoder(self.device, self.dtype)

    def release_text_encoder(self) -> None:
        self.text_encoder = self.audio = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def encode_frames(self, frames: list[Image.Image]) -> torch.Tensor:
        array = np.stack([np.asarray(f.convert("RGB"), dtype=np.float32) for f in frames]) / 127.5 - 1.0
        video = torch.from_numpy(array).permute(3, 0, 1, 2)[None].to(self.device, self.dtype)
        return self.vae(video).to(self.dtype).cpu()

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        return self.encode_frames([image])

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> dict[str, torch.Tensor]:
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            video, audio = self.text_encoder.encode(prompt)
        return {"embeds": video[0].to(self.dtype).cpu(), "audio_embeds": audio[0].to(self.dtype).cpu()}

    @torch.no_grad()
    def encode_item(self, item: Any, caption: str) -> tuple[torch.Tensor, dict[str, Any], list, Image.Image]:
        if item.path.suffix.lower() in IMAGE_EXTS:
            raise RuntimeError(f"{self.name} trains on video clips; '{item.path.name}' is a picture.")
        frames = self.fit_frames(item.frames or 1)
        fps = item.fps or FPS
        clip = load_clip(item.path, item.bucket, frames, fps, item.start, item.video_transform())
        latent = self.encode_frames(clip)
        seconds = frames / fps
        steps = round(seconds * AUDIO_STEPS_PER_SECOND)
        wave = None if item.muted else load_audio(item.audio_path or item.path, AUDIO_RATE, item.start, seconds)
        silence = torch.zeros(2, int(round(seconds * AUDIO_RATE)))
        sound = self.audio(log_mel((silence if wave is None else wave).to(self.device)))[0]
        sound = F.pad(sound.t()[None], (0, max(0, steps - sound.shape[0])), mode="replicate")[0].t()[:steps]
        conditioning = {**self.encode_prompt(caption), "fps": fps, "audio": sound.cpu(), "audio_supervised": wave is not None}
        return latent, conditioning, [], clip[len(clip) // 2]

    def load_transformer(self, gradient_checkpointing: bool) -> None:
        plan = memory_plan_from(self.params)
        self.transformer = self.files.transformer(torch.device("cpu") if plan.active or self.block_devices else self.device, self.dtype)
        if self.block_devices:
            from latentflow.training.memory.block_devices import place_blocks_across_devices

            self.transformer.block_runner = place_blocks_across_devices(
                self.transformer, list(self.transformer.transformer_blocks), self.block_devices, plan, self.dtype
            ).run
        elif plan.active:
            swapper = apply_memory_plan(self.transformer, list(self.transformer.transformer_blocks), plan, self.device)
            self.transformer.block_runner = swapper.run if swapper else None
        self.transformer.gradient_checkpointing = gradient_checkpointing

    def add_lora(self, rank: int, alpha: float, targets: str, adapter: AdapterSpec, block_filter: str = "") -> list[torch.nn.Parameter]:
        requested = [t.strip().replace(".", r"\.") for t in targets.split(",") if t.strip()]
        usable = [t for t in requested if matching_linears(self.transformer, [t], block_filter=block_filter)]
        self.lora_targets = usable if requested and len(usable) == len(requested) else list(DEFAULT_TARGETS)
        return inject_lora(
            self.transformer,
            self.lora_targets,
            rank,
            alpha,
            adapter,
            None if self.block_devices else self.device,
            block_filter=block_filter,
        )

    def _context(self, conditioning: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """The frozen connectors, run on the prompt features."""
        with torch.no_grad():
            video = self.transformer.video_embeddings_connector.run(
                conditioning["embeds"][None].to(self.device, self.dtype), CONTEXT_TOKENS)
            audio = self.transformer.audio_embeddings_connector.run(
                conditioning["audio_embeds"][None].to(self.device, self.dtype), CONTEXT_TOKENS)
        return video, audio

    def predict(self, noisy: torch.Tensor, sigma: torch.Tensor, conditioning: dict[str, Any],
                references: list | None = None) -> torch.Tensor:
        if references:
            raise RuntimeError("LTX-2.5 reference conditioning is not implemented.")
        level = float(sigma.reshape(-1)[0])
        _, channels, frames, height, width = noisy.shape
        video = noisy.to(self.device).flatten(2).transpose(1, 2)
        clean = conditioning.get("audio")
        if clean is None:
            clean = torch.zeros(round(((frames - 1) * TIME_STRIDE + 1) / FPS * AUDIO_STEPS_PER_SECOND), channels)
        clean = clean.to(self.device).float()
        noise = torch.randn_like(clean)
        audio = ((1.0 - level) * clean + level * noise)[None]
        keyframes = torch.zeros(1, video.shape[1], 1, device=self.device)
        keyframes[:, : height * width] = 1.0
        level_of = lambda count: torch.full((1, count), level, device=self.device)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            video_context, audio_context = self._context(conditioning)
            velocity, sound_velocity = self.transformer(
                video, video_positions(frames, height, width, conditioning.get("fps", FPS), self.device), level_of(video.shape[1]), video_context,
                audio, audio_positions(audio.shape[1], self.device), level_of(audio.shape[1]), audio_context,
                torch.tensor([level], device=self.device), keyframes)
        supervised = conditioning.get("audio_supervised")
        self._extra = F.mse_loss(sound_velocity[0].float(), noise - clean) if supervised else None
        return velocity.transpose(1, 2).reshape(1, channels, frames, height, width)

    def extra_loss(self) -> torch.Tensor | None:
        extra, self._extra = self._extra, None
        return extra

    def decode_latent(self, latent: torch.Tensor) -> Image.Image:
        raise RuntimeError("LTX-2.5 previews need its video decoder, which is not implemented yet.")

    def sample(self, conditioning: dict, negative: dict, width: int, height: int, steps: int, cfg: float, seed: int) -> Image.Image:
        raise RuntimeError("LTX-2.5 samples are not implemented yet: bypass the Validation Sampler.")

    def save_lora(self, path: Path) -> None:
        save_lora(self.transformer, path, {"base_model": self.name, "trainer": "LatentFlow"})
