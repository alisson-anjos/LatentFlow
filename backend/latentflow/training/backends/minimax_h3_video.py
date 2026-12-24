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
import random
import zlib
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
from latentflow.models.common.spatial_key import KeyFit, missing_share
from latentflow.models.minimax_h3.merged_middle import MergedMiddle, MiddleRoute
from latentflow.models.minimax_h3.video_patches import FlexPatch, Route
from latentflow.models.minimax_h3 import video_text
from latentflow.models.minimax_h3.audio_vae import CHANNELS, SAMPLE_RATE, STEPS_PER_SECOND
from latentflow.models.minimax_h3.image_vae import RATIO
from latentflow.models.minimax_h3.video_vae import denormalise_video, latent_steps, normalise_video, video_to_pixels, video_to_rgb
from latentflow.models.minimax_h3.video_weights import H3VideoFiles
from latentflow.training.backends.base import TrainingBackend
from latentflow.training.validation import base_prediction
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
    supports_patch_plan = True
    supports_guide_start = True
    supports_merged_middle = True

    def __init__(self, dit_params: dict[str, Any], device: torch.device) -> None:
        super().__init__(dit_params, device)
        self.mode = "ref2va" if "ref2va" in str(dit_params.get("architecture", "")).lower() else "fl2va"
        self.name = f"MiniMax-H3-Video-{'Ref2VA' if self.mode == 'ref2va' else 'FL2VA'}"
        self.default_assistant = f"{_ADAPTERS}/" + ("minimax_h3_ref2va_training_adapter_v3.safetensors" if self.mode == "ref2va"
                                                    else "minimax_h3_training_adapter_v3.safetensors")
        self.local_mode = bool(dit_params.get("h3_local_residual")) and self.mode == "ref2va"
        self.local_block = 44
        self.files = H3VideoFiles(dit_params, self.mode)
        self.vae = self.audio = self.text_encoder = self.transformer = None
        self.lora_targets: list[str] = []
        self._extra: torch.Tensor | None = None
        self.last_video: list[Image.Image] = []

    fit_frames = staticmethod(fit_frames)

    def load_vae(self) -> None:
        self.vae = self.files.video_autoencoder(self.device, self.dtype)
        self.audio = None if self.local_mode else self.files.audio_encoder(self.device)

    def load_text_encoder(self) -> None:
        if self.local_mode and self.encoder_params.get("binding_tokenizer"):
            from latentflow.models.minimax_h3.text_encoder import load_text_encoder
            self.text_encoder = load_text_encoder(Path(self.encoder_params["model_repo_or_path"]),
                                                  Path(self.encoder_params["binding_tokenizer"]), self.device, self.dtype)
            return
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

    def _guide(self, path: Path, target: tuple[int, int], frames: int, item: Any) -> dict[str, Any]:
        """Media anchored at the first frame of the generated video, on its canvas."""
        fps = item.fps or FPS
        steps = round(frames / fps * STEPS_PER_SECOND)
        suffix = path.suffix.lower()
        latent = sound = None
        if suffix in IMAGE_EXTS:
            with Image.open(path) as source:
                latent = self.encode_image(ImageOps.fit(item.video_transform(guides=True)(ImageOps.exif_transpose(source).convert("RGB")), target, Image.Resampling.LANCZOS))
        elif suffix in AUDIO_EXTS:
            wave = load_audio(path, SAMPLE_RATE, 0.0, frames / fps)
            if wave is None:
                raise RuntimeError(f"{path.name} has no sound.")
            sound = self._sound(wave)[..., :steps]
        else:
            _, _, count, rate = probe_video(path)
            length = fit_frames(min(frames, int((count / rate - item.start) * fps + 1e-6)))
            latent = self.encode_frames(load_clip(path, target, length, fps, item.start, item.video_transform(guides=True)))
            wave = load_audio(path, SAMPLE_RATE, item.start, length / fps)
            sound = None if wave is None else self._sound(wave, round(length / fps * STEPS_PER_SECOND))
        return {"guide": sequence.Guide(0, 0 if latent is None else latent.shape[2], 0 if sound is None else sound.shape[-1]),
                "video": None if latent is None else sequence.patchify_video(latent.float()),
                "audio": None if sound is None else sequence.pack_audio(sound)}

    def split_guide(self, references: list, shape: tuple[int, ...]) -> tuple[torch.Tensor, list]:
        for index, reference in enumerate(references):
            if "guide" in reference and reference["video"] is not None:
                rows = reference["video"]
                if rows.shape[0] != shape[2] * (shape[3] // 2) * (shape[4] // 2):
                    raise RuntimeError("Start From Guide: the guide must have the size and length of the clip it belongs to.")
                return sequence.unpatchify_video(rows, *shape[2:]), [r for i, r in enumerate(references) if i != index]
        raise RuntimeError("Start From Guide: this clip has no guide video. Connect Melted Detail Pairs or set a guide folder.")

    def _reference(self, path: Path, target: tuple[int, int], frames: int, item: Any) -> tuple[video_text.Shown, dict[str, Any]]:
        fps = item.fps or FPS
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
                picture = item.video_transform(guides=True)(ImageOps.exif_transpose(source).convert("RGB"))
            picture = picture.resize(_fitted(*picture.size, edge), Image.Resampling.LANCZOS)
            latent = self.encode_image(picture)
            return (video_text.Shown("image", picture=picture),
                    {"ref": sequence.Reference("image", tuple(latent.shape[2:])), "video": sequence.patchify_video(latent.float()), "audio": None})
        width, height, count, rate = probe_video(path)
        length = fit_frames(min(frames, int(count / rate * fps)))
        clip = load_clip(path, _fitted(width, height, edge), length, fps, transform=item.video_transform(guides=True))
        latent = self.encode_frames(clip)
        wave = None if self.local_mode else load_audio(path, SAMPLE_RATE, 0.0, length / fps)
        sound = None if wave is None else self._sound(wave, round(length / fps * STEPS_PER_SECOND))
        return (video_text.Shown("video", frames=clip, has_audio=sound is not None),
                {"ref": sequence.Reference("video", tuple(latent.shape[2:]), 0 if sound is None else sound.shape[-1]),
                 "video": sequence.patchify_video(latent.float()), "audio": None if sound is None else sequence.pack_audio(sound)})

    def _encode_picture(self, item: Any, caption: str) -> tuple[torch.Tensor, dict[str, Any], list, Image.Image]:
        """A photo mixed into a dataset of clips: a video of one frame, with the guide pictures of the same crop."""
        if self.local_mode or self.mode == "fl2va":
            raise RuntimeError(f"{self.name}: '{item.path.name}' is a picture; this mode trains on video clips only.")
        if any(not self._is_guide(path) or path.suffix.lower() not in IMAGE_EXTS for path in item.guides):
            raise RuntimeError(f"{item.path.name}: a picture takes pictures from a guide* folder as its guides.")
        with Image.open(item.path) as source:
            picture = item.video_transform()(ImageOps.exif_transpose(source).convert("RGB"))
        picture = ImageOps.fit(picture, item.bucket, Image.Resampling.LANCZOS)
        latent = self.encode_image(picture)
        steps = max(1, round(STEPS_PER_SECOND / FPS))
        sound = self._sound(torch.zeros(2, int(round(SAMPLE_RATE / FPS))), steps)
        references = [self._guide(path, item.bucket, 1, item) for path in item.guides]
        segments = video_text.reference_segments(caption, []) if references else [caption or " "]
        return latent, {**self._prompt(segments), "audio": sound, "audio_supervised": False}, references, picture

    @torch.no_grad()
    def encode_item(self, item: Any, caption: str) -> tuple[torch.Tensor, dict[str, Any], list, Image.Image]:
        """One training clip -> (video latent, conditioning, references, preview picture)."""
        is_image = item.path.suffix.lower() in IMAGE_EXTS
        if is_image:
            return self._encode_picture(item, caption)
        fps = item.fps or FPS
        frames = fit_frames(item.frames or 5)
        clip = load_clip(item.path, item.bucket, frames, fps, item.start, item.video_transform())
        latent = self.encode_frames(clip)
        steps = round(frames / fps * STEPS_PER_SECOND)
        if self.local_mode:
            from safetensors.torch import load_file

            if len(item.guides) != 2 or item.start or item.ops or item.augment:
                raise ValueError("Local residual requires a picture and an aligned source without transforms")
            ordered = sorted(item.guides, key=lambda path: path.suffix.lower() not in IMAGE_EXTS)
            if ordered[0].suffix.lower() not in IMAGE_EXTS or ordered[1].suffix.lower() in IMAGE_EXTS | AUDIO_EXTS:
                raise ValueError("Expected picture and video references")
            for path in (item.path, ordered[1]):
                width, height, count, rate = probe_video(path)
                if (width, height) != item.bucket or count < frames or abs(rate - fps) > 0.01:
                    raise ValueError(f"{path.name}: expected {item.bucket} at {fps} fps with at least {frames} frames")
            shown, refs = zip(*(self._reference(path, item.bucket, frames, item) for path in ordered))
            if [r["ref"].kind for r in refs] != ["image", "video"] or refs[1]["ref"].shape != tuple(latent.shape[2:]):
                raise ValueError("Expected one picture and a source video matching the training grid")
            track = load_file(str(item.path.parent / "track" / (item.path.stem + ".safetensors")))
            grid = (latent.size(2), latent.size(3)//2, latent.size(4)//2)
            if track["visibility"].shape != grid or track["features"].shape != (*grid, 1024) or not track["visibility"].any():
                raise ValueError("Missing or misaligned source track")
            if not all(torch.isfinite(track[key]).all() for key in ("features", "visibility")) or not (
                (track["visibility"] >= 0) & (track["visibility"] <= 1)
            ).all():
                raise ValueError("Expected finite features and visibility in [0, 1]")
            prompt = self._prompt(video_text.reference_segments(caption, list(shown)))
            return latent, {**prompt, "features": track["features"], "visibility": track["visibility"]}, list(refs), clip[len(clip)//2]
        wave = None if item.muted else load_audio(item.audio_path or item.path, SAMPLE_RATE, item.start, frames / fps)
        sound = self._sound(torch.zeros(2, int(round(frames / fps * SAMPLE_RATE))) if wave is None else wave, steps)
        references: list = []
        if self.mode == "fl2va":
            keyframes = [clip[0], clip[-1]]
            for frame, picture in zip((0, frames - 1), keyframes):
                encoded = self.encode_image(picture)
                references.append({"guide": sequence.Guide(frame, 1), "video": sequence.patchify_video(encoded.float()), "audio": None})
            segments = video_text.keyframe_segments(caption, keyframes)
        elif not item.guides and not self.params.get("is_edit_training", False):
            mix = str((self.patch_plan or {}).get("conditioning_mix", "dataset"))
            if mix == "mixed_t2v_fl2va_ref2va":
                stem = item.path.stem
                crc = zlib.crc32(stem.encode("utf-8"))
                if stem.startswith("t2v__"):
                    kind = "t2v"
                elif stem.startswith("fl2va__"):
                    kind = "fl2va"
                elif stem.startswith("ref2va__"):
                    kind = "ref2va"
                else:
                    kind = ("t2v", "fl2va", "ref2va")[crc % 3]
                if kind == "t2v":
                    segments = [caption or " "]
                elif kind == "fl2va":
                    first = clip[0]
                    encoded = self.encode_image(first)
                    references.append(
                        {"guide": sequence.Guide(0, 1), "video": sequence.patchify_video(encoded.float()), "audio": None}
                    )
                    segments = video_text.keyframe_segments(caption, [first])
                else:
                    rng = random.Random(crc)
                    pick = rng.randint(max(1, len(clip) // 3), len(clip) - 1) if len(clip) > 1 else 0
                    pic = clip[pick]
                    w, h = pic.size
                    cw = max(32, int(round(w * rng.uniform(0.82, 0.96))))
                    ch = max(32, int(round(h * rng.uniform(0.82, 0.96))))
                    cw, ch = min(w, cw), min(h, ch)
                    x0 = rng.randint(0, max(0, w - cw))
                    y0 = rng.randint(0, max(0, h - ch))
                    pic = pic.crop((x0, y0, x0 + cw, y0 + ch))
                    if rng.random() < 0.35:
                        pic = ImageOps.mirror(pic)
                    edge = min(REFERENCE_SHORT_EDGE, min(item.bucket))
                    ref_pic = pic.resize(_fitted(*pic.size, edge), Image.Resampling.LANCZOS)
                    encoded = self.encode_image(ref_pic)
                    references.append(
                        {
                            "ref": sequence.Reference("image", tuple(encoded.shape[2:])),
                            "video": sequence.patchify_video(encoded.float()),
                            "audio": None,
                        }
                    )
                    if "<Picture 1>" in (caption or ""):
                        ref_caption = caption
                    elif (crc >> 8) % 2 == 0:
                        ref_caption = f"Featuring the subject and scene from <Picture 1>. {caption or ''}".strip()
                    else:
                        base_cap = (caption or "A cinematic video shot.").strip()
                        ref_caption = (
                            "subject_definitions:\n"
                            "<Subject 1> is the main subject and visual environment shown in <Picture 1>.\n\n"
                            "retention_analysis:\n"
                            "<Subject 1> (appears in [Shot 1]): fully_preserved - retains visual identity, textures, and scene details from <Picture 1>.\n\n"
                            "detailed_description:\n"
                            f"[Shot 1] Featuring <Subject 1> from <Picture 1>. {base_cap}"
                        )
                    segments = video_text.reference_segments(
                        ref_caption, [video_text.Shown("image", picture=ref_pic)]
                    )
            else:
                # Text-only Ref2VA uses the same prompt segments as unconditioned-by-media validation.
                segments = [caption or " "]
        else:
            if not item.guides:
                raise RuntimeError(f"{self.name} edit training needs references: set the Dataset Loader 'Guide Mode' to a folder mode.")
            shown, native = [], []
            for path in item.guides:
                if self._is_guide(path):
                    references.append(self._guide(path, item.bucket, frames, item))
                else:
                    view, packed = self._reference(path, item.bucket, frames, item)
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
        if self.local_mode:
            if self.patch_plan or self.merged_middle:
                raise RuntimeError("Patch Plan and Merged Middle do not combine with H3 Local Residual.")
            from latentflow.models.minimax_h3.local_residual import LocalReferenceResidual
            self.transformer.requires_grad_(False)
            self.branch = LocalReferenceResidual(rank=rank).to(self.device)
            self.transformer.blocks[self.local_block].local_residual = self.branch
            return list(self.branch.parameters())
        requested = [t.strip().replace(".", r"\.") for t in targets.split(",") if t.strip()]
        exclude = ("token_refiner.",) if self.patch_plan else ()
        usable = [t for t in requested if matching_linears(self.transformer, [t], block_filter=block_filter, exclude_prefixes=exclude)]
        self.lora_targets = usable if requested and len(usable) == len(requested) else list(DEFAULT_TARGETS)
        trainable = inject_lora(
            self.transformer,
            self.lora_targets,
            rank,
            alpha,
            adapter,
            None if self.block_devices else self.device,
            block_filter=block_filter,
            exclude_prefixes=exclude,
        )
        return self._attach_merged_middle(trainable) + self._attach_patch_plan()

    def _attach_merged_middle(self, trainable: list[torch.nn.Parameter]) -> list[torch.nn.Parameter]:
        """Middle blocks on 1x4x4 tokens (Merged Middle node), with the Spatial Key that restores the detail."""
        p = self.merged_middle
        if not p:
            return trainable
        if self.patch_plan:
            raise RuntimeError("Merged Middle does not combine with a Patch Plan: both change the size of the tokens.")
        key = p.get("key")
        middle = MergedMiddle(self.transformer.config.width, int(p.get("first_blocks", 4)), int(p.get("last_blocks", 16)),
                              float(p.get("noise_from", 0.0)), float(p.get("noise_to", 1.0)),
                              {"rank": int(key.get("rank", 256)), "blocks": int(key.get("flow_blocks", 2))} if key else None)
        middle.span(len(self.transformer.blocks))
        middle.to(self.transformer.video_patch_proj.weight.device)  # the solved part of the key stays fixed
        self.transformer.merged_middle = middle
        own = [p for p in middle.parameters() if p.requires_grad]
        if bool(p.get("train_lora", False)):
            return trainable + own
        if not own:
            raise RuntimeError("Merged Middle: nothing to train. Connect a Spatial Key or turn on 'Train the LoRA too'.")
        for parameter in trainable:
            parameter.requires_grad_(False)
        return own

    def _attach_patch_plan(self) -> list[torch.nn.Parameter]:
        """Coarser tokens for the generated video (Patch Plan node), trained with the adapter."""
        p = self.patch_plan
        if not p:
            return []
        flex = FlexPatch(self.transformer.config.width, str(p.get("fine_patch", "2x2x2")), str(p.get("coarse_patch", "none")),
                         float(p.get("coarse_from", 0.7)), bool(p.get("level_embedding", True)))
        if not flex.changes_anything:
            return []
        native_in, native_out = self.transformer.video_patch_proj, self.transformer.final_layer.video_out
        flex.init_from(native_in, native_out)
        flex.to(native_in.weight.device).requires_grad_(True)
        self.transformer.flex_patch = flex
        return list(flex.parameters())

    def _forward(self, video: torch.Tensor, sound: torch.Tensor, level: float, sound_level: float,
                 conditioning: dict[str, Any], references: list) -> tuple[torch.Tensor, torch.Tensor]:
        """Velocities towards the noise of the video latent (1, 24, t, h, w) and the sound latent (2, 32, steps)."""
        size = tuple(video.shape[2:])
        steps = sound.shape[-1]
        tags = conditioning["tags"]
        flex = getattr(self.transformer, "flex_patch", None)
        groups = flex.groups(*size, level) if flex is not None and flex.enabled else None
        plan = sequence.packed_sequence(tags, size, steps, self.device, [r["guide"] for r in references if "guide" in r],
                                        [r["ref"] for r in references if "ref" in r], groups)
        generator = torch.Generator("cpu").manual_seed(_SEED)
        pictures = []
        for reference in references:
            if reference["video"] is not None:
                clean = reference["video"].float()
                noise = torch.randn(clean.shape, generator=generator)
                pictures.append(PICTURE_NOISE_TIME * clean + (1.0 - PICTURE_NOISE_TIME) * noise)
        sounds = [r["audio"].float() for r in references if r["audio"] is not None]
        generated = sequence.patchify_video(video.float())
        route = None if groups is None else Route(flex, groups, groups.split(generated), level)
        video_rows = torch.cat([*(p.to(self.device) for p in pictures), generated if route is None else generated[:0]])
        audio_rows = torch.cat([*(s.to(self.device) for s in sounds), sequence.pack_audio(sound.float())])
        times = torch.full((plan.rows,), 1.0 - level, device=self.device)
        times[plan.audio_rows] = 1.0 - sound_level
        times[plan.video_rows[: plan.video_conditions]] = max(1.0 - level, PICTURE_NOISE_TIME)
        times[plan.audio_rows[: plan.audio_conditions]] = 1.0
        local = None
        if self.local_mode and torch.is_grad_enabled() and "visibility" not in conditioning:
            raise ValueError("Local residual requires source tracks")
        if self.local_mode and "visibility" in conditioning:
            start = int(plan.video_rows[0])
            src = int(plan.video_rows[len(pictures[0])])
            dst = int(plan.video_rows[plan.video_conditions])
            local = (start, src, dst, dst + len(pictures[1]), conditioning["features"].reshape(-1, 1024).to(self.device),
                     conditioning["visibility"].flatten().to(self.device))
        module = getattr(self.transformer, "merged_middle", None)
        middle = None
        if module is not None:
            begin, stop = module.span(len(self.transformer.blocks))
            middle = MiddleRoute(module, (size[0], size[1] // 2, size[2] // 2), level, begin, stop)
        unique, index = torch.unique(times, return_inverse=True)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            pictures_out, sounds_out = self.transformer(video_rows, audio_rows, conditioning["embeds"].to(self.device), plan, unique,
                                                        index, local, **({} if route is None else {"patches": route}),
                                                        **({} if middle is None else {"middle": middle}))
        velocity = -sequence.unpatchify_video(pictures_out if route is not None else pictures_out[plan.video_conditions :], *size)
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

    # --- merged middle ---------------------------------------------------------------------
    def capture_inner_states(self, on: bool) -> None:
        module = getattr(self.transformer, "merged_middle", None)
        if module is not None:
            module.capture = on

    def inner_match_loss(self) -> torch.Tensor | None:
        module = getattr(self.transformer, "merged_middle", None)
        return module.match_loss() if module is not None else None

    @torch.no_grad()
    def fit_spatial_key(self, pairs, ridge: float, linear: bool = True) -> tuple[float, float | None] | None:
        """Measure the size of the lost detail and solve the linear part of the key (``linear``). ``pairs``
        yields ``predict`` arguments; every one runs the frozen model and the merged one on the same input. Every fifth
        pair (four at most) is kept out of the solution to check it. Noise levels outside the merged range are skipped.
        Returns the share of the lost detail explained on the used and on the unseen pairs."""
        module = getattr(self.transformer, "merged_middle", None)
        if module is None or module.key is None:
            return None
        fit, unseen = KeyFit(self.transformer.config.width, self.device), []
        module.capture = True
        try:
            for index, (args, kwargs) in enumerate(pairs):
                base_prediction(self, args, kwargs)
                self.predict(*args, **kwargs)
                self._extra = None
                pair = module.take_pair()
                if pair is None:
                    continue
                fine, change, target, grid = pair
                if index % 5 == 4 and len(unseen) < 4:
                    unseen.append((fine.cpu(), change.cpu(), target.cpu(), grid, float(args[1])))
                else:
                    fit.add(fine, change, target, grid)
        finally:
            module.capture, module.last_open, module.target = False, None, None
        explained = fit.solve(module.key, ridge, anchor=linear)
        checks = []
        for fine, change, target, grid, level in unseen:
            fine, change, target = (t.to(self.device) for t in (fine, change, target))
            checks.append(1.0 - float(missing_share(module.key(fine, change, grid, level), fine, target, grid)))
        return explained, sum(checks) / len(checks) if checks else None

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
        if self.local_mode:
            from safetensors.torch import save_file
            save_file(self.branch.state_dict(), str(path), metadata={"format": "lf_h3_local_v1", "block": str(self.local_block)})
            return
        save_lora(self.transformer, path, {"base_model": self.name, "trainer": "LatentFlow"})
