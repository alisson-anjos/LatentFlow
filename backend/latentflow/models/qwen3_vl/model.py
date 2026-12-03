"""Vision and language together: prompt assembly, positions and token generation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image
from torch import Tensor, nn

from latentflow.models.qwen3_vl.config import END_TOKENS, IMAGE_TOKEN, VISION_END, VISION_START, TextConfig, VisionConfig
from latentflow.models.qwen3_vl.preprocess import MAX_PIXELS, MERGE, prepare
from latentflow.models.qwen3_vl.text import LanguageModel
from latentflow.models.qwen3_vl.tokenizer import QwenVLTokenizer
from latentflow.models.qwen3_vl.vision import VisionTower


@dataclass
class Prompt:
    ids: Tensor  # (1, length)
    embeddings: Tensor  # (1, length, hidden) with the picture tokens filled in
    positions: Tensor  # (3, length)
    image_mask: Tensor  # (length,)
    deepstack: list[Tensor] | None


def positions_for(ids: list[int], grids: list[tuple[int, int]], device: torch.device) -> Tensor:
    """Text counts upwards; a picture keeps one time position and spans rows and columns from there."""
    out: list[Tensor] = []
    current, index, picture = 0, 0, 0
    while index < len(ids):
        if ids[index] == IMAGE_TOKEN:
            rows, cols = (side // MERGE for side in grids[picture])
            r, c = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij")
            out.append(torch.stack((torch.zeros_like(r), r, c)).reshape(3, -1) + current)
            current += max(rows, cols)
            index += rows * cols
            picture += 1
        else:
            out.append(torch.full((3, 1), current, device=device))
            current += 1
            index += 1
    return torch.cat(out, dim=1)


class Qwen3VL(nn.Module):
    def __init__(self, text: TextConfig, vision: VisionConfig) -> None:
        super().__init__()
        self.visual = VisionTower(vision)
        self.language_model = LanguageModel(text)

    def attach(self, tokenizer: QwenVLTokenizer) -> "Qwen3VL":
        self.tokenizer = tokenizer
        return self

    @property
    def device(self) -> torch.device:
        return self.language_model.embed_tokens.weight.device

    @torch.no_grad()
    def prepare_prompt(self, images: list[Image.Image], text: str, system: str = "", max_pixels: int = MAX_PIXELS) -> Prompt:
        pictures, grids = [], []
        for image in images:
            patches, grid = prepare(image, max_pixels)
            pictures.append(self.visual(patches.to(self.device), grid))
            grids.append(grid)
        ids = self.tokenizer.chat([rows * cols // MERGE**2 for rows, cols in grids], text, system)
        tensor = torch.tensor([ids], device=self.device)
        embeddings = self.language_model.embed_tokens(tensor)
        mask = tensor[0] == IMAGE_TOKEN
        deepstack = None
        if pictures:
            embeddings = embeddings.clone()
            embeddings[0, mask] = torch.cat([tokens for tokens, _ in pictures]).to(embeddings.dtype)
            deepstack = [torch.cat([side[i] for _, side in pictures]) for i in range(len(pictures[0][1]))]
        return Prompt(tensor, embeddings, positions_for(ids, grids, self.device), mask, deepstack)

    def logits(self, hidden: Tensor) -> Tensor:
        # the output layer shares its weights with the token embedding
        return hidden.float() @ self.language_model.embed_tokens.weight.float().t()

    @torch.no_grad()
    def generate(self, images: list[Image.Image], text: str, system: str = "", max_new_tokens: int = 384,
                 temperature: float = 0.0, seed: int = 0, max_pixels: int = MAX_PIXELS) -> str:
        prompt = self.prepare_prompt(images, text, system, max_pixels)
        generator = torch.Generator(self.device).manual_seed(seed)
        hidden, cache, _ = self.language_model(prompt.embeddings, prompt.positions, None, prompt.image_mask, prompt.deepstack)
        position = int(prompt.positions.max()) + 1
        produced: list[int] = []
        for _ in range(max_new_tokens):
            scores = self.logits(hidden[0, -1])
            if temperature > 0:
                token = int(torch.multinomial(torch.softmax(scores / temperature, dim=-1), 1, generator=generator))
            else:
                token = int(scores.argmax())
            if token in END_TOKENS:
                break
            produced.append(token)
            step = self.language_model.embed_tokens(torch.tensor([[token]], device=self.device))
            hidden, cache, _ = self.language_model(step, torch.full((3, 1), position, device=self.device), cache)
            position += 1
        return self.tokenizer.decode(produced).strip()
