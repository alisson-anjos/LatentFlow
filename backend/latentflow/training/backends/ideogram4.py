"""Ideogram 4 text-to-image training on LatentFlow's pure PyTorch implementation."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.lora import inject_lora, matching_linears, save_lora
from latentflow.models.ideogram4 import sampling
from latentflow.models.ideogram4.latent_norm import get_latent_norm
from latentflow.models.ideogram4.transformer import QWEN3_VL_ACTIVATION_LAYERS
from latentflow.models.ideogram4.weights import MAX_TOKENS, Ideogram4_6Files, Ideogram4Files
from latentflow.training.backends.base import TrainingBackend
from latentflow.training.memory import apply_memory_plan, memory_plan_from

DEFAULT_TARGETS = ("qkv", "o", "w1", "w2", "w3")


class Ideogram4Backend(TrainingBackend):
    name = "Ideogram-4"
    size_multiple = 16  # 8x FLUX.2 32ch VAE and 2x2 patchify -> 128ch
    supports_block_parallel = True

    def __init__(self, dit_params: dict[str, Any], device: torch.device) -> None:
        super().__init__(dit_params, device)
        self.files = Ideogram4Files(dit_params)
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
        # Raw 32ch KL mean (bypass FLUX.2 batch-norm; Ideogram 4 uses its own 128ch latent norm)
        mean, _ = self.vae.encoder(pixels).chunk(2, dim=1)
        z = sampling.patchify_latents(mean, patch_size=2)
        shift, scale = get_latent_norm(z.device, z.dtype)
        return ((z - shift) / scale).cpu()

    @torch.no_grad()
    def decode_latent(self, latent: torch.Tensor) -> Image.Image:
        z = latent.to(self.device, self.dtype)
        shift, scale = get_latent_norm(z.device, z.dtype)
        raw = sampling.unpatchify_latents(z * scale + shift, patch_size=2)
        pixels = self.vae.decoder(raw)[0].float().clamp(-1, 1)
        return Image.fromarray(((pixels.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).round().astype(np.uint8))

    def decode_pixels(self, latent: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            z = latent.to(self.device, self.dtype)
            shift, scale = get_latent_norm(z.device, z.dtype)
            raw = sampling.unpatchify_latents(z * scale + shift, patch_size=2)
            return self.vae.decoder(raw)

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> dict[str, torch.Tensor]:
        ids, _ = self.text_encoder.tokenize(prompt, MAX_TOKENS)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            # Extract and concatenate the 13 Qwen3-VL layers -> [1, L, 53248]
            per_layer = self.text_encoder.batch_states([ids], QWEN3_VL_ACTIVATION_LAYERS)
            cat = torch.cat([layer_out[0] for layer_out in per_layer], dim=-1).unsqueeze(0).cpu()
        mask = torch.ones((1, cat.shape[1]), dtype=torch.long)
        return {"embeds": cat, "mask": mask}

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
            raise RuntimeError("Ideogram-4 trains text-to-image only.")
        embeds = conditioning["embeds"].to(self.device, self.dtype)
        mask = conditioning.get("mask")
        if mask is None:
            mask = torch.ones((embeds.shape[0], embeds.shape[1]), dtype=torch.long, device=self.device)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            return sampling.predict_velocity(
                self.transformer,
                noisy.to(self.device, self.dtype),
                sigma.to(self.device).float(),
                embeds,
                mask.to(self.device),
            )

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
        noise = torch.randn((1, 128, height // 16, width // 16), generator=generator).to(self.device, self.dtype)
        was_training = self.transformer.training
        self.transformer.eval()
        try:
            with self.assistant_off():
                latent = sampling.sample(
                    lambda x, sigma, positive: self.predict(x, sigma, conditioning if positive else negative).to(x.dtype),
                    noise,
                    width,
                    height,
                    steps,
                    cfg,
                )
        finally:
            self.transformer.train(was_training)
        return self.decode_latent(latent)

    def save_lora(self, path: Path) -> None:
        save_lora(self.transformer, path, {"base_model": self.name, "trainer": "LatentFlow"})


class Ideogram4_6Backend(Ideogram4Backend):
    """Ideogram 4.6 dev text-to-image + reference-image editing training backend (pure PyTorch)."""

    name = "Ideogram-4.6"
    default_assistant = "ostris/ideogram_4_training_adapter/ideogram46_training_adapter_v1.safetensors"

    def __init__(self, dit_params: dict[str, Any], device: torch.device) -> None:
        super().__init__(dit_params, device)
        self.files = Ideogram4_6Files(dit_params)

    def predict(
        self,
        noisy: torch.Tensor,
        sigma: torch.Tensor,
        conditioning: dict[str, torch.Tensor],
        references: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        embeds = conditioning["embeds"].to(self.device, self.dtype)
        mask = conditioning.get("mask")
        if mask is None:
            mask = torch.ones((embeds.shape[0], embeds.shape[1]), dtype=torch.long, device=self.device)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            return sampling.predict_velocity_4_6(
                self.transformer,
                noisy.to(self.device, self.dtype),
                sigma.to(self.device).float(),
                embeds,
                mask.to(self.device),
                references=references,
            )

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
        references: list[torch.Tensor] | None = None,
    ) -> Image.Image:
        generator = torch.Generator("cpu").manual_seed(seed)
        noise = torch.randn((1, 128, height // 16, width // 16), generator=generator).to(self.device, self.dtype)
        was_training = self.transformer.training
        self.transformer.eval()
        try:
            with self.assistant_off():
                latent = sampling.sample_4_6(
                    lambda x, sigma, positive: self.predict(
                        x, sigma, conditioning if positive else negative, references=references
                    ).to(x.dtype),
                    noise,
                    width,
                    height,
                    steps,
                    cfg,
                )
        finally:
            self.transformer.train(was_training)
        return self.decode_latent(latent)
