"""MAGI-2 (482B mixture of experts, video and sound): LoRA training and few-step distillation.

The frozen weights (EntroPack or W4A8) are read one layer at a time; the adapters stay on the GPU. LoRA files are
written as the MAGI-2 ComfyUI node reads them.
"""

from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image

from latentflow.models.common.adapters import AdapterSpec, LoRALinear
from latentflow.models.common.lora import inject_lora, matching_linears
from latentflow.models.magi2 import Magi2Config, Magi2Transformer, lora_file
from latentflow.models.magi2.sequence import latent_lengths
from latentflow.models.magi2.weights import REPO, Magi2Files, open_weights
from latentflow.training.backends.base import TrainingBackend
from latentflow.training.dmd2.settings import Clip, Stream

FPS = 12.5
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

    def __init__(self, dit_params: dict[str, Any], device: torch.device) -> None:
        super().__init__(dit_params, device)
        self.files = Magi2Files(dit_params)
        self.cfg: Magi2Config = self.files.config()
        self.vae = self.text_encoder = None
        self.transformer: Magi2Transformer | None = None
        self.lora_targets: list[str] = []
        self.adapter_size = (0, 0.0)
        self.quantized_format = ""

    @staticmethod
    def fit_frames(count: int) -> int:
        return (max(count, 1) - 1) // TIME_STRIDE * TIME_STRIDE + 1

    # --- encoders ---
    def load_vae(self) -> None:
        raise RuntimeError("Training MAGI-2 on video files is not available yet: LatentFlow cannot encode video and sound "
                           "for it. What works is few-step distillation, which learns from prompts alone: open the "
                           "template 'MAGI-2 Few-Step Distillation (DMD2)'.")

    def encode_item(self, item: Any, caption: str) -> Any:
        self.load_vae()

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        self.load_vae()

    def load_text_encoder(self) -> None:
        from latentflow.models.magi2.text_encoder import Magi2TextEncoder, text_encoder_path

        self.text_encoder = Magi2TextEncoder(text_encoder_path(self.params), self.device)

    def release_text_encoder(self) -> None:
        if self.text_encoder is not None:
            self.text_encoder.close()
        self.text_encoder = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def encode_prompts(self, prompts: list[str], progress: Callable[[int, int], None]) -> list[dict[str, torch.Tensor]]:
        """All prompts together: the 27B text encoder is read from the disk once."""
        return [{"embeds": embeds} for embeds in self.text_encoder.encode(prompts, progress)]

    def encode_prompt(self, prompt: str) -> dict[str, torch.Tensor]:
        return self.encode_prompts([prompt], lambda done, total: None)[0]

    # --- model ---
    def load_transformer(self, gradient_checkpointing: bool) -> None:
        self.cfg = self.files.config()
        weights = self.params.get("magi2_weights")  # tests hand them over directly
        if weights is None:
            weights = open_weights(self.files.transformer_path(), self.cfg, self.device, float(self.params.get("ram_cache_gb") or 0.0))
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

    # --- one prediction ---
    def predict(self, noisy: torch.Tensor, sigma: torch.Tensor, conditioning: dict[str, Any], references: list | None = None) -> torch.Tensor:
        """Velocity of the picture at noise level ``sigma``, without sound rows."""
        if references:
            raise RuntimeError("MAGI-2 references are not available in training yet.")
        silent = torch.zeros(0, self.cfg.audio_channels, device=self.device)
        video, sound = self.few_step_streams()
        level = float(sigma.reshape(-1)[0])
        out, _ = self.transformer(noisy[0].to(self.device), silent, conditioning["embeds"].to(self.device), level,
                                  sound.level(video.position(level)), float(conditioning.get("fps", FPS)))
        return out[None]

    def decode_latent(self, latent: torch.Tensor) -> Image.Image:
        raise RuntimeError("LatentFlow cannot show MAGI-2 videos yet. Load the saved LoRA in the MAGI-2 ComfyUI node to see them.")

    def sample(self, conditioning: dict, negative: dict, width: int, height: int, steps: int, cfg: float, seed: int) -> Image.Image:
        raise RuntimeError("LatentFlow cannot generate MAGI-2 samples yet: bypass the Validation Sampler and load the saved "
                           "LoRA in the MAGI-2 ComfyUI node.")
