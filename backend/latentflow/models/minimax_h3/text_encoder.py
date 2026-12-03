"""The prompt encoder of MiniMax-H3: Qwen3-VL-32B cut after 50 language layers, without the final norm.
Prompts are plain text (no chat template); reference pictures come first, each announced by a label."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch import Tensor, nn

from latentflow.models.common.comfy_files import ComfyFile
from latentflow.models.common.nvfp4 import LEAVES, use_nvfp4_layers
from latentflow.models.common.convrot import int8_key, int8_markers, use_int8_layers
from latentflow.models.common.weights import build_and_load
from latentflow.models.minimax_h3.image_sampling import PICTURE_TAG, TEXT_TAG
from latentflow.models.qwen3_vl.config import IMAGE_TOKEN, VISION_END, VISION_START, TextConfig, VisionConfig
from latentflow.models.qwen3_vl.model import Qwen3VL, positions_for
from latentflow.models.qwen3_vl.preprocess import prepare
from latentflow.models.qwen3_vl.tokenizer import QwenVLTokenizer

TEXT = TextConfig(vocab_size=151936, hidden_size=5120, intermediate_size=25600, num_layers=50, num_heads=64,
                  num_kv_heads=8, head_dim=128)
VISION = VisionConfig(hidden_size=1152, intermediate_size=4304, depth=27, num_heads=16, out_hidden_size=5120,
                      deepstack=(8, 16, 24))
MAX_TOKENS = 4096
VISION_MAX_PIXELS = 16_777_216


class H3TextEncoder(nn.Module):
    def __init__(self, text: TextConfig = TEXT, vision: VisionConfig = VISION) -> None:
        super().__init__()
        self.model = Qwen3VL(text, vision)
        self.model.language_model.norm = nn.Identity()

    def attach(self, tokenizer: QwenVLTokenizer) -> "H3TextEncoder":
        self.tokenizer = tokenizer
        return self

    @torch.no_grad()
    def encode_segments(self, segments: list) -> tuple[Tensor, Tensor]:
        """``segments`` in order: a string (text) or a (patches, grid) block of one picture or video frame pair.
        Returns (tokens, 5120) states and the (tokens,) modality tags."""
        model = self.model
        language = model.language_model
        device = language.embed_tokens.weight.device
        ids: list[int] = []
        tags: list[int] = []
        seen, grids = [], []
        for segment in segments:
            if isinstance(segment, str):
                words = self.tokenizer.encode(segment)[:MAX_TOKENS]
                ids += words
                tags += [TEXT_TAG] * len(words)
                continue
            patches, grid = segment
            seen.append(model.visual(patches.to(device), grid))
            grids.append(grid)
            count = grid[0] * grid[1] // 4
            block = [VISION_START, *([IMAGE_TOKEN] * count), VISION_END]  # placeholders, overwritten by the features
            ids += block
            tags += [PICTURE_TAG] * len(block)
        tensor = torch.tensor(ids, device=device)
        embeddings = language.embed_tokens(tensor[None])
        mask = tensor == IMAGE_TOKEN
        deepstack = None
        if seen:
            embeddings = embeddings.clone()
            embeddings[0, mask] = torch.cat([tokens for tokens, _ in seen]).to(embeddings.dtype)
            deepstack = [torch.cat([side[i] for _, side in seen]) for i in range(len(seen[0][1]))]
        states = language(embeddings, positions_for(ids, grids, device), None, mask, deepstack, keep=False)[0]
        return states[0], torch.tensor(tags, dtype=torch.long)

    def encode(self, prompt: str, pictures: list[Image.Image] | None = None) -> tuple[Tensor, Tensor]:
        """MiniMax-H3-Image prompts: labelled reference pictures, then the text."""
        segments: list = []
        for index, picture in enumerate(pictures or [], start=1):
            segments += [f"Picture {index}: ", prepare(picture, VISION_MAX_PIXELS)]
        return self.encode_segments([*segments, prompt or " "])


def _module_name(name: str) -> str:
    """Name in the file -> name in the module."""
    return f"model.language_model.{name.removeprefix('model.')}" if name.startswith("model.") else f"model.{name}"


def _load_nvfp4(file: Path, tokenizer_json: Path, device: torch.device, dtype: torch.dtype) -> H3TextEncoder:
    """The 4 bit checkpoint (about 16 GB): its nvfp4 layers stay packed, the int8 embedding is expanded."""
    source = ComfyFile(file)
    packed = {_module_name(layer) for layer, d in source.formats.items() if d["format"] == "nvfp4"}
    smoothed = {_module_name(layer) for layer in source.formats if f"{layer}.pre_quant_scale" in source.keys}

    def convert(name: str, tensor: Tensor) -> tuple[str, Tensor]:
        target = _module_name(name)
        layer, _, leaf = target.rpartition(".")
        return (f"{layer}.{LEAVES[leaf]}" if layer in packed and leaf in LEAVES else target), tensor

    model = build_and_load(lambda: use_nvfp4_layers(H3TextEncoder(), packed, smoothed), [file], device, dtype, convert=convert,
                           native=lambda n: n.rpartition(".")[2] in LEAVES.values(), keep=("nvfp4",))
    return model.attach(QwenVLTokenizer(tokenizer_json))


def load_text_encoder(file: Path, tokenizer_json: Path, device: torch.device, dtype: torch.dtype) -> H3TextEncoder:
    if any(d["format"] == "nvfp4" for d in ComfyFile(file).formats.values()):
        return _load_nvfp4(file, tokenizer_json, device, dtype)
    markers = int8_markers([file])
    renamed = {f"model.language_model.{name.removeprefix('model.')}" if name.startswith("model.") else f"model.{name}": group
               for name, group in markers.items()}

    def convert(name: str, tensor: Tensor) -> tuple[str, Tensor]:
        target = f"model.language_model.{name.removeprefix('model.')}" if name.startswith("model.") else f"model.{name}"
        if name.endswith(".comfy_quant"):
            return f"skip:{name}", tensor
        return int8_key(target, renamed), tensor

    model = build_and_load(lambda: use_int8_layers(H3TextEncoder(), renamed), [file], device, dtype,
                           convert=convert, native=lambda n: n.endswith(".scale"), ignore_unused=("skip:",))
    return model.attach(QwenVLTokenizer(tokenizer_json))
