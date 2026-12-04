"""MiniMax-H3-Image text to image and reference edit training on LatentFlow's own implementation.

The released checkpoint is distilled to six noise levels with one output head each, so training draws its
noise levels from that grid."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.lora import inject_lora, matching_linears, save_lora
from latentflow.models.minimax_h3 import image_sampling as sampling
from latentflow.models.minimax_h3.image_vae import RATIO, denormalise, normalise, to_pixels, to_rgb
from latentflow.models.minimax_h3.image_weights import H3ImageFiles
from latentflow.training.backends.base import TrainingBackend
from latentflow.training.memory import apply_memory_plan, memory_plan_from

DEFAULT_TARGETS = (r"attn\.qkv_proj", r"attn\.out_proj", r"mlp\.fc1", r"mlp\.fc2")
VISION_SHORT_EDGE = 1024
_REFERENCE_SEED = 1234


def vision_copy(image: Image.Image) -> Image.Image:
    """The size at which the prompt encoder looks at a reference."""
    scale = VISION_SHORT_EDGE / min(image.size)
    size = tuple(max(32, round(side * scale / 32) * 32) for side in image.size)
    return image if size == image.size else image.resize(size, Image.Resampling.LANCZOS)


class MiniMaxH3ImageBackend(TrainingBackend):
    name = "MiniMax-H3-Image"
    size_multiple = 32  # 16x autoencoder and 2x2 patches
    supports_references = True
    prompt_sees_references = True
    supports_block_parallel = True
    sigma_grid = sampling.SIGMAS
    #: references keep their own shape with the short edge in 1024..2048, as the model was trained (ai-toolkit)
    reference_short_edges = (1024, 2048)
    supports_assistant = True
    #: the released checkpoint is step and guidance distilled; plain flow training on it breaks pictures
    default_assistant = "ostris/minimax_h3_training_adapter/minimax_h3_image_training_adapter_v1.safetensors"

    def __init__(self, dit_params: dict[str, Any], device: torch.device) -> None:
        super().__init__(dit_params, device)
        self.files = H3ImageFiles(dit_params)
        self.vae = self.text_encoder = self.transformer = None
        self.lora_targets: list[str] = []

    def load_vae(self) -> None:
        self.vae = self.files.autoencoder(self.device)

    def load_text_encoder(self) -> None:
        self.text_encoder = self.files.text_encoder(self.device, self.dtype)

    def release_text_encoder(self) -> None:
        self.text_encoder = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        width, height = (side // RATIO * RATIO for side in image.size)
        array = np.asarray(image.convert("RGB"), dtype=np.float32)[:height, :width] / 255.0
        rgb = torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0).to(self.device)
        mean, _ = self.vae.encode(to_pixels(rgb))
        return normalise(mean).to(self.dtype).cpu()

    def decode_pixels(self, latent: torch.Tensor) -> torch.Tensor:
        return to_rgb(self.vae.decode(denormalise(latent.to(self.device)))).clamp(0, 1) * 2.0 - 1.0

    @torch.no_grad()
    def decode_latent(self, latent: torch.Tensor) -> Image.Image:
        rgb = to_rgb(self.vae.decode(denormalise(latent.to(self.device))))[0].clamp(0, 1)
        return Image.fromarray((rgb.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8))

    @torch.no_grad()
    def encode_prompt(self, prompt: str, pictures: list[Image.Image] | None = None) -> dict[str, torch.Tensor]:
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            states, tags = self.text_encoder.encode(prompt, [vision_copy(p) for p in pictures or []])
        return {"embeds": states.to(self.dtype).cpu(), "tags": tags}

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

    def predict(self, noisy: torch.Tensor, sigma: torch.Tensor, conditioning: dict[str, torch.Tensor],
                references: list[torch.Tensor] | None = None) -> torch.Tensor:
        level = float(sigma.reshape(-1)[0])
        target = noisy.to(self.device, torch.float32)
        generator = torch.Generator("cpu").manual_seed(_REFERENCE_SEED)
        held = []
        for reference in references or []:
            clean = reference.to(self.device, torch.float32)
            noise = torch.randn(clean.shape, generator=generator).to(self.device)
            held.append(sampling.REFERENCE_TIME * clean + (1.0 - sampling.REFERENCE_TIME) * noise)
        rows = torch.cat([sampling.patchify(t) for t in (*held, target)])
        tags = conditioning["tags"]
        plan = sampling.layout(tags, [t.shape[-2:] for t in held], target.shape[-2:], self.device)
        times = [1.0 - level, *([sampling.REFERENCE_TIME] if held else [])]
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            out = self.transformer(rows, conditioning["embeds"].to(self.device), plan.positions,
                                   torch.tensor(times, device=self.device), plan.time_index, plan.tags, sampling.head_for(level))
        # the model predicts towards the data; training and sampling work towards the noise
        return -sampling.unpatchify(out[plan.reference_rows :], *target.shape[-2:])

    @torch.no_grad()
    def sample(self, conditioning: dict[str, torch.Tensor], negative: dict[str, torch.Tensor],
               width: int, height: int, steps: int, cfg: float, seed: int,
               references: list[torch.Tensor] | None = None) -> Image.Image:
        canvas_width, canvas_height = sampling.canvas(width, height)
        generator = torch.Generator("cpu").manual_seed(seed)
        noise = torch.randn((1, 24, canvas_height // RATIO, canvas_width // RATIO), generator=generator).to(self.device)
        was_training = self.transformer.training
        self.transformer.eval()

        def velocity(x: torch.Tensor, level: float, positive: bool) -> torch.Tensor:
            sigma = torch.tensor([level], device=self.device)
            return self.predict(x, sigma, conditioning if positive else negative, references).float()

        try:
            with self.assistant_off():
                latent = sampling.sample(velocity, noise, cfg)  # six distilled steps, whatever ``steps`` asks for
        finally:
            self.transformer.train(was_training)
        picture = self.decode_latent(latent)
        return picture if picture.size == (width, height) else picture.resize((width, height), Image.Resampling.LANCZOS)

    def save_lora(self, path: Path) -> None:
        save_lora(self.transformer, path, {"base_model": self.name, "trainer": "LatentFlow"})
