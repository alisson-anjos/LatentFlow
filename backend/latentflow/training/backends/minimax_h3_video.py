"""MiniMax-H3 video training: FL2VA (first and last frame) and Ref2VA. Video and sound are denoised together; the
sound is supervised when the clip has one.

Ref2VA takes two kinds of conditioning, freely mixed:

* **references** (pictures, videos, sounds, in folder order), which the prompt can name as ``<Picture 1>``,
  ``<Video 1>``, ``<Audio 1>`` and the prompt encoder looks at;
* **guide latents**, anchored on the timeline of the generated video: every file of a folder whose name starts with
  ``guide``, and with *Align Video Refs* every reference video. The prompt encoder never sees them.

*Control Latent Only* hides the references from the prompt encoder as well."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from latentflow.engine.audio import AUDIO_EXTS, load_audio
from latentflow.engine.dataset_stream import IMAGE_EXTS
from latentflow.engine.video import load_clip, probe_video, write_video
from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.lora import inject_lora, matching_linears, save_lora
from latentflow.models.minimax_h3 import video_sequence as sequence
from latentflow.models.minimax_h3 import video_text
from latentflow.models.minimax_h3.audio_vae import CHANNELS, SAMPLE_RATE, STEPS_PER_SECOND
from latentflow.models.minimax_h3.image_vae import RATIO
from latentflow.models.minimax_h3.video_vae import denormalise_video, latent_steps, normalise_video, video_to_pixels, video_to_rgb
from latentflow.models.minimax_h3.video_weights import H3VideoFiles
from latentflow.training.backends.base import TrainingBackend
from latentflow.training.memory import apply_memory_plan, memory_plan_from

FPS = 24
DEFAULT_TARGETS = (r"attn\.qkv_proj", r"attn\.out_proj", r"mlp\.fc1", r"mlp\.fc2")
PICTURE_NOISE_TIME = 0.999  # picture conditions are held almost clean
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
#: reference pictures and videos are never encoded larger than this short edge (or the target's)
REFERENCE_SHORT_EDGE = 768
_SEED = 4321
_ADAPTERS = "ostris/minimax_h3_training_adapter"


def fit_frames(count: int) -> int:
    """The nearest valid length at or below ``count``: 17 n + 5."""
    return max(5, (count - 5) // 17 * 17 + 5)


def _fitted(width: int, height: int, short_edge: int) -> tuple[int, int]:
    scale = short_edge / min(width, height)
    return tuple(max(32, int(round(side * scale / 32)) * 32) for side in (width, height))


def sound_level_for(level: float) -> float:
    """The sound noise level the model pairs with a video noise level: both come from one base time, shifted by
    12 for video and 3 for sound (the sampler's two schedules), so training uses the same pairing."""
    base = level / (VIDEO_SHIFT - (VIDEO_SHIFT - 1.0) * level) if level < 1.0 else 1.0
    return AUDIO_SHIFT * base / (1.0 + (AUDIO_SHIFT - 1.0) * base)


def _schedule(steps: int, shift: float) -> list[float]:
    base = torch.linspace(1.0, 0.0, steps + 1)
    return (shift * base / (1 + (shift - 1) * base)).tolist()


class MiniMaxH3VideoBackend(TrainingBackend):
    name = "MiniMax-H3-Video"
    size_multiple = 32
    supports_video = True
    supports_references = True
    supports_block_parallel = True
    owns_samples = True
    supports_assistant = True

    def __init__(self, dit_params: dict[str, Any], device: torch.device) -> None:
        super().__init__(dit_params, device)
        self.mode = "ref2va" if "ref2va" in str(dit_params.get("architecture", "")).lower() else "fl2va"
        self.name = f"MiniMax-H3-Video-{'Ref2VA' if self.mode == 'ref2va' else 'FL2VA'}"
        self.default_assistant = f"{_ADAPTERS}/" + ("minimax_h3_ref2va_training_adapter_v3.safetensors" if self.mode == "ref2va"
                                                    else "minimax_h3_training_adapter_v3.safetensors")
        self.files = H3VideoFiles(dit_params, self.mode)
        self.vae = self.audio = self.text_encoder = self.transformer = None
        self.lora_targets: list[str] = []
        self._extra: torch.Tensor | None = None
        self.last_video: list[Image.Image] = []

    fit_frames = staticmethod(fit_frames)

    def load_vae(self) -> None:
        self.vae = self.files.video_autoencoder(self.device, self.dtype)
        self.audio = self.files.audio_encoder(self.device)

    def load_text_encoder(self) -> None:
        self.text_encoder = self.files.text_encoder(self.device, self.dtype)

    def release_text_encoder(self) -> None:
        self.text_encoder = self.audio = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- encoding --------------------------------------------------------------------------
    def _pixels(self, frames: list[Image.Image]) -> torch.Tensor:
        array = np.stack([np.asarray(f.convert("RGB"), dtype=np.float32) for f in frames]) / 255.0
        return video_to_pixels(torch.from_numpy(array).permute(3, 0, 1, 2)[None].to(self.device)).to(self.dtype)

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """One picture -> normalised latent (1, 24, 1, h, w)."""
        width, height = (side // RATIO * RATIO for side in image.size)
        pixels = self._pixels([image.crop((0, 0, width, height))])
        return normalise_video(self.vae.encode_image(pixels[:, :, 0])).to(self.dtype).cpu()

    @torch.no_grad()
    def encode_frames(self, frames: list[Image.Image]) -> torch.Tensor:
        return normalise_video(self.vae.encode_video(self._pixels(frames))).to(self.dtype).cpu()

    @torch.no_grad()
    def _sound(self, wave: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        latent = self.audio(wave.to(self.device))
        if steps is not None:
            latent = F.pad(latent, (0, max(0, steps - latent.shape[-1])), mode="replicate")[..., :steps]
        return latent.cpu()

    def _prompt(self, segments: list) -> dict[str, Any]:
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            states, tags = self.text_encoder.encode_segments(segments)
        return {"embeds": states.to(self.dtype).cpu(), "tags": tags}

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> dict[str, Any]:
        """Text only (used by validation samples)."""
        return self._prompt([prompt or " "])

    def _is_guide(self, path: Path) -> bool:
        return path.parent.name.lower().startswith("guide") or (
            bool(self.params.get("align_video_refs")) and path.suffix.lower() not in IMAGE_EXTS | AUDIO_EXTS)

    def _guide(self, path: Path, target: tuple[int, int], frames: int) -> dict[str, Any]:
        """Media anchored at the first frame of the generated video, on its canvas."""
        steps = round(frames / FPS * STEPS_PER_SECOND)
        suffix = path.suffix.lower()
        latent = sound = None
        if suffix in IMAGE_EXTS:
            with Image.open(path) as source:
                latent = self.encode_image(ImageOps.fit(ImageOps.exif_transpose(source).convert("RGB"), target, Image.Resampling.LANCZOS))
        elif suffix in AUDIO_EXTS:
            wave = load_audio(path, SAMPLE_RATE, 0.0, frames / FPS)
            if wave is None:
                raise RuntimeError(f"{path.name} has no sound.")
            sound = self._sound(wave)[..., :steps]
        else:
            _, _, count, rate = probe_video(path)
            length = fit_frames(min(frames, int(count / rate * FPS)))
            latent = self.encode_frames(load_clip(path, target, length, FPS))
            wave = load_audio(path, SAMPLE_RATE, 0.0, length / FPS)
            sound = None if wave is None else self._sound(wave, round(length / FPS * STEPS_PER_SECOND))
        return {"guide": sequence.Guide(0, 0 if latent is None else latent.shape[2], 0 if sound is None else sound.shape[-1]),
                "video": None if latent is None else sequence.patchify_video(latent.float()),
                "audio": None if sound is None else sequence.pack_audio(sound)}

    def _reference(self, path: Path, target: tuple[int, int], frames: int) -> tuple[video_text.Shown, dict[str, Any]]:
        edge = min(REFERENCE_SHORT_EDGE, min(target))
        suffix = path.suffix.lower()
        if suffix in AUDIO_EXTS:
            wave = load_audio(path, SAMPLE_RATE)
            if wave is None:
                raise RuntimeError(f"{path.name} has no sound.")
            latent = self._sound(wave)
            return (video_text.Shown("audio"),
                    {"ref": sequence.Reference("audio", None, latent.shape[-1]), "video": None, "audio": sequence.pack_audio(latent)})
        if suffix in IMAGE_EXTS:
            with Image.open(path) as source:
                picture = ImageOps.exif_transpose(source).convert("RGB")
            picture = picture.resize(_fitted(*picture.size, edge), Image.Resampling.LANCZOS)
            latent = self.encode_image(picture)
            return (video_text.Shown("image", picture=picture),
                    {"ref": sequence.Reference("image", tuple(latent.shape[2:])), "video": sequence.patchify_video(latent.float()), "audio": None})
        width, height, count, rate = probe_video(path)
        length = fit_frames(min(frames, int(count / rate * FPS)))
        clip = load_clip(path, _fitted(width, height, edge), length, FPS)
        latent = self.encode_frames(clip)
        wave = load_audio(path, SAMPLE_RATE, 0.0, length / FPS)
        sound = None if wave is None else self._sound(wave, round(length / FPS * STEPS_PER_SECOND))
        return (video_text.Shown("video", frames=clip, has_audio=sound is not None),
                {"ref": sequence.Reference("video", tuple(latent.shape[2:]), 0 if sound is None else sound.shape[-1]),
                 "video": sequence.patchify_video(latent.float()), "audio": None if sound is None else sequence.pack_audio(sound)})

    @torch.no_grad()
    def encode_item(self, item: Any, caption: str) -> tuple[torch.Tensor, dict[str, Any], list, Image.Image]:
        """One training clip -> (video latent, conditioning, references, preview picture)."""
        is_image = item.path.suffix.lower() in IMAGE_EXTS
        if is_image:
            raise RuntimeError(f"{self.name} trains on video clips; '{item.path.name}' is a picture.")
        frames = fit_frames(item.frames or 5)
        clip = load_clip(item.path, item.bucket, frames, FPS, item.start, item.operated)
        latent = self.encode_frames(clip)
        steps = round(frames / FPS * STEPS_PER_SECOND)
        wave = load_audio(item.path, SAMPLE_RATE, item.start, frames / FPS)
        sound = self._sound(torch.zeros(2, int(round(frames / FPS * SAMPLE_RATE))) if wave is None else wave, steps)
        references: list = []
        if self.mode == "fl2va":
            keyframes = [clip[0], clip[-1]]
            for frame, picture in zip((0, frames - 1), keyframes):
                encoded = self.encode_image(picture)
                references.append({"guide": sequence.Guide(frame, 1), "video": sequence.patchify_video(encoded.float()), "audio": None})
            segments = video_text.keyframe_segments(caption, keyframes)
        else:
            if not item.guides:
                raise RuntimeError(f"{self.name} needs references: set the Dataset Loader 'Guide Mode' to a folder mode.")
            shown, native = [], []
            for path in item.guides:
                if self._is_guide(path):
                    references.append(self._guide(path, item.bucket, frames))
                else:
                    view, packed = self._reference(path, item.bucket, frames)
                    shown.append(view)
                    native.append(packed)
            references += native  # guides come first in the sequence
            if all(r["video"] is None for r in references):
                raise RuntimeError(f"{item.path.name}: at least one reference or guide must be a picture or a video.")
            segments = video_text.reference_segments(caption, [] if self.params.get("control_latent_only") else shown)
        conditioning = {**self._prompt(segments), "audio": sound, "audio_supervised": wave is not None}
        return latent, conditioning, references, clip[len(clip) // 2]

    # --- model -----------------------------------------------------------------------------
    def load_transformer(self, gradient_checkpointing: bool) -> None:
        plan = memory_plan_from(self.params)
        self.transformer = self.files.transformer(torch.device("cpu") if plan.active or self.block_devices else self.device, self.dtype)
        if self.block_devices:
            from latentflow.training.memory.block_devices import place_blocks_across_devices

            self.transformer.block_runner = place_blocks_across_devices(
                self.transformer, list(self.transformer.blocks), self.block_devices, plan, self.dtype
            ).run
        elif plan.active:
            swapper = apply_memory_plan(self.transformer, list(self.transformer.blocks), plan, self.device)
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

    def _forward(self, video: torch.Tensor, sound: torch.Tensor, level: float, sound_level: float,
                 conditioning: dict[str, Any], references: list) -> tuple[torch.Tensor, torch.Tensor]:
        """Velocities towards the noise of the video latent (1, 24, t, h, w) and the sound latent (2, 32, steps)."""
        size = tuple(video.shape[2:])
        steps = sound.shape[-1]
        tags = conditioning["tags"]
        plan = sequence.packed_sequence(tags, size, steps, self.device, [r["guide"] for r in references if "guide" in r],
                                        [r["ref"] for r in references if "ref" in r])
        generator = torch.Generator("cpu").manual_seed(_SEED)
        pictures = []
        for reference in references:
            if reference["video"] is not None:
                clean = reference["video"].float()
                noise = torch.randn(clean.shape, generator=generator)
                pictures.append(PICTURE_NOISE_TIME * clean + (1.0 - PICTURE_NOISE_TIME) * noise)
        sounds = [r["audio"].float() for r in references if r["audio"] is not None]
        video_rows = torch.cat([*(p.to(self.device) for p in pictures), sequence.patchify_video(video.float())])
        audio_rows = torch.cat([*(s.to(self.device) for s in sounds), sequence.pack_audio(sound.float())])
        times = torch.full((plan.rows,), 1.0 - level, device=self.device)
        times[plan.audio_rows] = 1.0 - sound_level
        times[plan.video_rows[: plan.video_conditions]] = max(1.0 - level, PICTURE_NOISE_TIME)
        times[plan.audio_rows[: plan.audio_conditions]] = 1.0
        unique, index = torch.unique(times, return_inverse=True)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            pictures_out, sounds_out = self.transformer(video_rows, audio_rows, conditioning["embeds"].to(self.device), plan, unique, index)
        velocity = -sequence.unpatchify_video(pictures_out[plan.video_conditions :], *size)
        sound_velocity = -sequence.unpack_audio(sounds_out[plan.audio_conditions :], steps)
        return velocity, sound_velocity

    def predict(self, noisy: torch.Tensor, sigma: torch.Tensor, conditioning: dict[str, Any],
                references: list | None = None) -> torch.Tensor:
        level = float(sigma.reshape(-1)[0])
        clean = conditioning.get("audio")
        if clean is None:
            clean = torch.zeros(sequence.STEREO, CHANNELS, round(((noisy.shape[2] - 2) // 5 * 17 + 5) / FPS * STEPS_PER_SECOND))
        clean = clean.to(self.device).float()
        noise = torch.randn_like(clean)
        sound_level = sound_level_for(level)
        velocity, sound_velocity = self._forward(noisy.to(self.device), (1.0 - sound_level) * clean + sound_level * noise,
                                                 level, sound_level, conditioning, references or [])
        self._extra = F.mse_loss(sound_velocity.float(), noise - clean) if conditioning.get("audio_supervised") else None
        return velocity

    def extra_loss(self) -> torch.Tensor | None:
        extra, self._extra = self._extra, None
        return extra

    # --- outputs ---------------------------------------------------------------------------
    @torch.no_grad()
    def decode_latent(self, latent: torch.Tensor) -> Image.Image:
        """The middle moment of a video latent as a picture."""
        middle = latent.shape[2] // 2
        z = denormalise_video(latent[:, :, middle : middle + 1].to(self.device)).to(self.dtype)
        rgb = video_to_rgb(self.vae.decode_image(z)[:, :, None])[0, :, 0]
        return Image.fromarray((rgb.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))

    @torch.no_grad()
    def sample(self, conditioning: dict[str, Any], negative: dict[str, Any], width: int, height: int, steps: int,
               cfg: float, seed: int, references: list | None = None, frames: int = 39) -> Image.Image:
        frames = fit_frames(frames)
        generator = torch.Generator("cpu").manual_seed(seed)
        video = torch.randn((1, 24, latent_steps(frames), height // RATIO, width // RATIO), generator=generator).to(self.device)
        sound = torch.randn((sequence.STEREO, CHANNELS, round(frames / FPS * STEPS_PER_SECOND)), generator=generator).to(self.device)
        levels, sound_levels = _schedule(steps, VIDEO_SHIFT), _schedule(steps, AUDIO_SHIFT)
        was_training = self.transformer.training
        self.transformer.eval()
        try:
            with self.assistant_off():
                for i in range(steps):
                    velocity, sound_velocity = self._forward(video, sound, levels[i], sound_levels[i], conditioning, references or [])
                    if cfg != 1.0:
                        other, other_sound = self._forward(video, sound, levels[i], sound_levels[i], negative, references or [])
                        velocity, sound_velocity = other + cfg * (velocity - other), other_sound + cfg * (sound_velocity - other_sound)
                    video = video + (levels[i + 1] - levels[i]) * velocity.float()
                    sound = sound + (sound_levels[i + 1] - sound_levels[i]) * sound_velocity.float()
        finally:
            self.transformer.train(was_training)
        decoded = video_to_rgb(self.vae.decode_video(denormalise_video(video).to(self.dtype)))[0]
        self.last_video = [Image.fromarray((f.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)) for f in decoded.unbind(1)]
        return self.last_video[len(self.last_video) // 2]

    def save_video(self, path: Path) -> None:
        write_video(path, self.last_video, FPS)

    def save_lora(self, path: Path) -> None:
        save_lora(self.transformer, path, {"base_model": self.name, "trainer": "LatentFlow"})
