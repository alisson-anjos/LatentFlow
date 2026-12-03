"""Prompt encoding: Qwen3-VL-8B hidden states before the final norm, with conditioning pictures inline."""

from __future__ import annotations

import torch
from PIL import Image

from latentflow.models.qwen3_vl.config import IMAGE_TOKEN, VISION_END, VISION_START
from latentflow.models.qwen3_vl.model import Qwen3VL, positions_for
from latentflow.models.qwen3_vl.preprocess import MERGE, patchify

SYSTEM = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"


def on_white(image: Image.Image) -> Image.Image:
    """The vision encoder saw transparency composited over white; only the autoencoder reads the alpha."""
    if image.mode != "RGBA":
        return image.convert("RGB")
    canvas = Image.new("RGB", image.size, (255, 255, 255))
    canvas.paste(image, mask=image.getchannel("A"))
    return canvas


def _patches(image: Image.Image) -> tuple[torch.Tensor, tuple[int, int]]:
    import numpy as np

    # the picture keeps the size of its latent (multiples of 32), so every vision token covers four latent tokens
    pixels = torch.from_numpy(np.asarray(on_white(image), dtype=np.float32).copy()).permute(2, 0, 1) / 127.5 - 1.0
    return patchify(pixels)


@torch.no_grad()
def encode_prompt(model: Qwen3VL, prompt: str, pictures: list[Image.Image] = ()) -> dict[str, torch.Tensor]:
    """Returns ``embeds`` (1, L, D) and ``slots`` (L,) marking vision tokens; the system turn is cut off."""
    tokenizer = model.tokenizer
    grids, tokens, sides = [], [], []
    ids = tokenizer.encode(SYSTEM)
    dropped = len(ids)
    ids += tokenizer.encode("<|im_start|>user\n")
    for index, image in enumerate(pictures, start=1):
        patches, grid = _patches(image)
        merged, side = model.visual(patches.to(model.device), grid)
        grids.append(grid), tokens.append(merged), sides.append(side)
        label = f"<image{index}>" if index == 1 else f" <image{index}>"
        ids += tokenizer.encode(label) + [VISION_START, *([IMAGE_TOKEN] * (grid[0] * grid[1] // MERGE**2)), VISION_END]
    ids += tokenizer.encode(f"{prompt or ' '}<|im_end|>\n<|im_start|>assistant\n")
    tensor = torch.tensor([ids], device=model.device)
    embeddings = model.language_model.embed_tokens(tensor)
    mask = tensor[0] == IMAGE_TOKEN
    deepstack = None
    if tokens:
        embeddings = embeddings.clone()
        embeddings[0, mask] = torch.cat(tokens).to(embeddings.dtype)
        deepstack = [torch.cat([side[i] for side in sides]) for i in range(len(sides[0]))]
    positions = positions_for(ids, grids, model.device)
    _, _, states = model.language_model(embeddings, positions, None, mask, deepstack)
    return {"embeds": states[-1][:, dropped:], "slots": mask[dropped:]}
