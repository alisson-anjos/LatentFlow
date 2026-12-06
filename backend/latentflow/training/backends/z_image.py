"""Z-Image / Z-Image-Turbo text-to-image training on LatentFlow's pure PyTorch implementation."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.lora import inject_lora, matching_linears, save_lora
from latentflow.models.z_image import sampling
from latentflow.models.z_image.weights import MAX_TOKENS, TEMPLATE, ZImageFiles
from latentflow.training.backends.base import TrainingBackend
from latentflow.training.memory import apply_memory_plan, memory_plan_from

DEFAULT_TARGETS = (
    r"attention\.to_q",
    r"attention\.to_k",
    r"attention\.to_v",
    r"attention\.to_out\.0",
    r"feed_forward\.w1",
    r"feed_forward\.w2",
    r"feed_forward\.w3",
)


class ZImageBackend(TrainingBackend):
    name = "Z-Image"
    size_multiple = 16  # 8x KL VAE and 2x2 patchify
    supports_block_parallel = True

    def __init__(self, dit_params: dict[str, Any], device: torch.device) -> None:
        super().__init__(dit_params, device)
        self.files = ZImageFiles(dit_params)
        self.vae = self.text_encoder = self.transformer = None
        self.lora_targets: list[str] = []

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
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        pixels = torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0).to(self.device, self.dtype)
        return self.vae.encode(pixels).cpu()

    @torch.no_grad()
    def decode_latent(self, latent: torch.Tensor) -> Image.Image:
        pixels = self.vae.decode(latent.to(self.device, self.dtype))[0].float().clamp(-1, 1)
        return Image.fromarray(((pixels.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).round().astype(np.uint8))

    def decode_pixels(self, latent: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            return self.vae.decode(latent.to(self.device, self.dtype))

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> dict[str, torch.Tensor]:
        ids, _ = self.text_encoder.tokenize(TEMPLATE.format(prompt), MAX_TOKENS)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            embeds = self.text_encoder.batch_states([ids], [-2])[0][0].unsqueeze(0).cpu()
        return {"embeds": embeds}

    def load_transformer(self, gradient_checkpointing: bool) -> None:
        plan = memory_plan_from(self.params)
        self.transformer = self.files.transformer(
            torch.device("cpu") if plan.active or self.block_devices else self.device,
            self.dtype,
        )
        if self.block_devices:
            from latentflow.training.memory.block_devices import place_blocks_across_devices

            self.transformer.block_runner = place_blocks_across_devices(
                self.transformer, list(self.transformer.layers), self.block_devices, plan, self.dtype
            ).run
        elif plan.active:
            swapper = apply_memory_plan(self.transformer, list(self.transformer.layers), plan, self.device)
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

    def predict(
        self,
        noisy: torch.Tensor,
        sigma: torch.Tensor,
        conditioning: dict[str, torch.Tensor],
        references: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if references:
            raise RuntimeError("Z-Image trains text-to-image only.")
        t_01 = (1.0 - sigma.to(self.device).float()).clamp(0.0, 1.0)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            raw = self.transformer(
                noisy.to(self.device, self.dtype),
                t_01,
                conditioning["embeds"].to(self.device, self.dtype),
            )
            return -raw

    @torch.no_grad()
    def sample(
        self,
        conditioning: dict[str, torch.Tensor],
        negative: dict[str, torch.Tensor],
        width: int,
        height: int,
        steps: int,
        cfg: float,
        seed: int,
    ) -> Image.Image:
        generator = torch.Generator("cpu").manual_seed(seed)
        noise = torch.randn((1, 16, height // 8, width // 8), generator=generator).to(self.device, self.dtype)
        was_training = self.transformer.training
        self.transformer.eval()
        try:
            with self.assistant_off():
                latent = sampling.sample(
                    lambda x, sigma, positive: self.predict(x, sigma, conditioning if positive else negative).to(x.dtype),
                    noise,
                    steps,
                    cfg,
                )
        finally:
            self.transformer.train(was_training)
        return self.decode_latent(latent)

    def save_lora(self, path: Path) -> None:
        save_lora(self.transformer, path, {"base_model": self.name, "trainer": "LatentFlow"})
