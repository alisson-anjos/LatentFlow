"""Qwen-Image 2.1 training (text to image and reference editing) on LatentFlow's own implementation."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.lora import inject_lora, matching_linears, save_lora
from latentflow.models.qwen_image21 import sampling
from latentflow.models.qwen_image21.prompt import encode_prompt
from latentflow.models.qwen_image21.weights import QwenImage21Files
from latentflow.training.backends.base import TrainingBackend
from latentflow.training.memory import apply_memory_plan, memory_plan_from

DEFAULT_TARGETS = (r"attn\.to_q", r"attn\.to_k", r"attn\.to_v", r"attn\.to_out\.0",
                   r"img_mlp\.proj", r"img_mlp\.out", r"img_mlp\.gate_layer")


class QwenImage21Backend(TrainingBackend):
    name = "Qwen-Image-2.1"
    size_multiple = 32  # 16x autoencoder and four latent tokens per vision token
    supports_references = True
    prompt_sees_references = True
    supports_block_parallel = True

    def __init__(self, dit_params: dict[str, Any], device: torch.device) -> None:
        super().__init__(dit_params, device)
        self.files = QwenImage21Files(dit_params)
        self.vae = self.text_encoder = self.transformer = None
        self.lora_targets: list[str] = []

    # --- preparation -------------------------------------------------------------
    def load_vae(self) -> None:
        self.vae = self.files.autoencoder(self.device, self.dtype)

    def load_text_encoder(self) -> None:
        self.text_encoder = self.files.text_encoder(self.device, self.dtype)

    def release_text_encoder(self) -> None:
        self.text_encoder = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        array = np.asarray(image.convert("RGBA"), dtype=np.float32) / 127.5 - 1.0
        pixels = torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0).to(self.device, self.dtype)
        return self.vae.encode(pixels).cpu()

    @torch.no_grad()
    def decode_latent(self, latent: torch.Tensor) -> Image.Image:
        pixels = self.vae.decode(latent.to(self.device, self.dtype))[0].float()
        image = Image.fromarray(((pixels.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).round().astype(np.uint8), "RGBA")
        return image if image.getchannel("A").getextrema()[0] < 250 else image.convert("RGB")

    def decode_pixels(self, latent: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            rgba = self.vae.decode(latent.to(self.device, self.dtype)).float()
        alpha = rgba[:, 3:4] * 0.5 + 0.5
        return rgba[:, :3] * alpha + (1.0 - alpha)  # over white, as the vision losses see pictures

    @torch.no_grad()
    def encode_prompt(self, prompt: str, pictures: Sequence[Image.Image] = ()) -> dict[str, torch.Tensor]:
        encoded = encode_prompt(self.text_encoder, prompt, list(pictures))
        return {"embeds": encoded["embeds"].cpu(), "slots": encoded["slots"].cpu()}

    # --- training -----------------------------------------------------------------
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
        # preset lists written for other architectures only partly match; use this model's own list then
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
        slots = conditioning["slots"].to(self.device)
        if references and not bool(slots.any()):
            raise RuntimeError("These references were not part of the prompt; encode the prompt with the same pictures.")
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            return self.transformer(noisy.to(self.device, self.dtype), sigma.to(self.device),
                                    conditioning["embeds"].to(self.device, self.dtype), slots,
                                    [r.to(self.device, self.dtype) for r in references or []])

    # --- outputs --------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, conditioning: dict[str, torch.Tensor], negative: dict[str, torch.Tensor],
               width: int, height: int, steps: int, cfg: float, seed: int,
               references: list[torch.Tensor] | None = None) -> Image.Image:
        height, width = height // 32 * 32, width // 32 * 32
        generator = torch.Generator("cpu").manual_seed(seed)
        noise = torch.randn((1, 64, height // 16, width // 16), generator=generator).to(self.device, self.dtype)
        was_training = self.transformer.training
        self.transformer.eval()
        try:
            with self.assistant_off():
                latent = sampling.sample(
                    lambda x, sigma, positive: self.predict(x, sigma, conditioning if positive else negative, references).to(x.dtype),
                    noise, steps, cfg)
        finally:
            self.transformer.train(was_training)
        return self.decode_latent(latent)

    def save_lora(self, path: Path) -> None:
        save_lora(self.transformer, path, {"base_model": self.name, "trainer": "LatentFlow"})
