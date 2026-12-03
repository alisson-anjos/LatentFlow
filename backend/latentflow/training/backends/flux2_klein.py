"""FLUX.2 Klein (base) training on LatentFlow's own pure PyTorch implementation."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.lora import inject_lora, save_lora
from latentflow.models.flux2_native import sampling
from latentflow.models.flux2_native.weights import Flux2Files
from latentflow.training.backends.base import TrainingBackend
from latentflow.training.memory.encoder import encoder_plan, place_encoder
from latentflow.training.memory import apply_memory_plan, memory_plan_from

#: every attention and MLP projection of the double and single stream blocks
DEFAULT_TARGETS = (
    r"img_attn\.qkv", r"img_attn\.proj", r"txt_attn\.qkv", r"txt_attn\.proj",
    r"img_mlp\.0", r"img_mlp\.2", r"txt_mlp\.0", r"txt_mlp\.2", r"linear1", r"linear2",
)


class Flux2KleinBackend(TrainingBackend):
    size_multiple = 16  # 8x VAE and 2x2 patches
    supports_references = True
    supports_block_parallel = True
    block_devices = ()

    def __init__(self, dit_params: dict[str, Any], device: torch.device) -> None:
        super().__init__(dit_params, device)
        self.files = Flux2Files(dit_params)
        self.name = self.files.variant.name
        self.vae = self.text_encoder = self.tokenizer = self.transformer = None
        self.lora_targets: list[str] = []
        self.lora_alpha = 1.0

    # --- preparation -------------------------------------------------------------
    def load_vae(self) -> None:
        self.vae = self.files.autoencoder(self.device, self.dtype)

    saves_encoder_memory = True

    def load_text_encoder(self) -> None:
        self.tokenizer = self.files.tokenizer()
        plan = encoder_plan(self.encoder_params)
        self.text_encoder = self.files.text_encoder(torch.device("cpu") if plan.active else self.device, self.dtype)
        if plan.active:
            self.text_encoder = place_encoder(self.text_encoder, self.text_encoder.layers, plan, self.device)

    def release_text_encoder(self) -> None:
        self.text_encoder = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        pixels = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device, self.dtype)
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
        ids, mask = self.tokenizer(prompt)
        return {"embeds": self.text_encoder(ids.to(self.device), mask.to(self.device)).cpu()}

    # --- training -----------------------------------------------------------------
    def load_transformer(self, gradient_checkpointing: bool) -> None:
        plan = memory_plan_from(self.params)
        self.transformer = self.files.transformer(torch.device("cpu") if plan.active or self.block_devices else self.device, self.dtype)
        blocks = [*self.transformer.double_blocks, *self.transformer.single_blocks]
        if self.block_devices:
            from latentflow.training.memory.block_devices import place_blocks_across_devices

            self.transformer.block_runner = place_blocks_across_devices(
                self.transformer, blocks, self.block_devices, plan, self.dtype
            ).run
        elif plan.active:
            swapper = apply_memory_plan(self.transformer, blocks, plan, self.device)
            self.transformer.block_runner = swapper.run if swapper else None
        self.transformer.gradient_checkpointing = gradient_checkpointing

    def add_lora(self, rank: int, alpha: float, targets: str, adapter: AdapterSpec, block_filter: str = "") -> list[torch.nn.Parameter]:
        from latentflow.models.common.lora import matching_linears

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
        tokens, image_ids = sampling.image_tokens(noisy.to(self.device, self.dtype))
        length = tokens.shape[1]
        if references:
            extra, extra_ids = sampling.reference_tokens([r.to(self.device, self.dtype) for r in references])
            tokens, image_ids = torch.cat((tokens, extra), dim=1), torch.cat((image_ids, extra_ids), dim=1)
        text = conditioning["embeds"].to(self.device, self.dtype)
        with torch.autocast(self.device.type, dtype=self.dtype):
            out = self.transformer(tokens, image_ids, sigma.to(self.device), text,
                                   sampling.text_ids(text.shape[0], text.shape[1], self.device))
        return sampling.tokens_to_latent(out[:, :length], noisy.shape[2], noisy.shape[3])

    # --- outputs --------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, conditioning: dict[str, torch.Tensor], negative: dict[str, torch.Tensor],
               width: int, height: int, steps: int, cfg: float, seed: int,
               references: list[torch.Tensor] | None = None) -> Image.Image:
        generator = torch.Generator("cpu").manual_seed(seed)
        noise = torch.randn((1, 128, height // 16, width // 16), generator=generator).to(self.device, self.dtype)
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
