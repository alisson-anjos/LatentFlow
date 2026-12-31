"""Qwen3.5-27B as MAGI-2 reads prompts: the hidden states of the prompt two layers below the top.

The weights stream from the W4A8 file one layer at a time, and every prompt goes through a layer before the next one is
read, so hundreds of prompts cost one pass over the file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn

from latentflow.models.moss_image.text_encoder import Layer, Qwen35Config
from latentflow.models.magi2.weights import REPO, PackedWeights

# The text around the prompt, verbatim: changing (or translating) it changes the features.
RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
BEFORE = f"<|im_start|>user\n{RULES}User Prompt:"
AFTER = "<|im_end|>\n"
MAX_TOKENS = 16384
SHAPE = Qwen35Config(hidden_size=5120, intermediate_size=17408, num_layers=64, num_heads=24, num_kv_heads=4, value_heads=48)
USED_LAYERS = 62  # the features are what enters the 63rd layer
PREFIX = "model.language_model."


def token_ids(tokenizer, prompt: str) -> tuple[list[int], int]:
    """Tokens of the message and the index of the first one of the prompt. The model was trained with the line break and
    the prompt tokenized apart. The end of the message belongs to the features too."""
    before, line, own, after = (tokenizer.encode(text, add_special_tokens=False).ids for text in (BEFORE, "\n", prompt, AFTER))
    if not own:
        raise ValueError("The prompt is empty.")
    if len(own) > MAX_TOKENS:
        raise ValueError(f"A MAGI-2 prompt has at most {MAX_TOKENS} tokens, this one has {len(own)}.")
    return before + line + own + after, len(before) + len(line)


class Magi2TextEncoder:
    def __init__(self, path: Path, device: torch.device, shape: Qwen35Config = SHAPE, used_layers: int = USED_LAYERS,
                 tokenizer=None) -> None:
        self.weights, self.device, self.shape, self.used_layers = PackedWeights(path), device, shape, used_layers
        self.tokenizer = tokenizer or self._tokenizer(path)

    @staticmethod
    def _tokenizer(path: Path):
        from tokenizers import Tokenizer

        from latentflow.models.common.downloads import fetch_file

        near = next((p for p in (path.parent / "tokenizer.json", path.parent / "text_encoder" / "tokenizer.json") if p.is_file()), None)
        return Tokenizer.from_file(str(near or fetch_file("Qwen/Qwen3.5-27B", "tokenizer.json")))

    def _embed(self, ids: list[int]) -> Tensor:
        if not hasattr(self, "_emb_w"):
            reader, name = self.weights.reader, f"{PREFIX}embed_tokens"
            self._emb_w = reader.read_tensor(f"{name}.weight", "cpu")
            self._emb_s = reader.read_tensor(f"{name}.weight_scale", "cpu") if f"{name}.weight_scale" in reader else None
        idx = torch.tensor(ids, dtype=torch.long)
        rows = self._emb_w[idx].float()
        if self._emb_s is not None:
            s = self._emb_s[idx].float() if (self._emb_s.ndim > 0 and self._emb_s.shape[0] == self._emb_w.shape[0]) else self._emb_s.float()
            rows = rows * s
        return rows.to(torch.bfloat16)[None]

    def _layer(self, index: int) -> Layer:
        with torch.device("meta"):
            layer = Layer(self.shape, (index + 1) % self.shape.full_every == 0)
        for name, _ in list(layer.named_parameters()):
            path, _, leaf = name.rpartition(".")
            value = self.weights.tensor(f"{PREFIX}layers.{index}.{name}", self.device)
            layer.get_submodule(path)._parameters[leaf] = nn.Parameter(value, requires_grad=False)
        return layer

    @torch.inference_mode()
    def encode(self, prompts: list[str], progress: Callable[[int, int], None] = lambda done, total: None, batch_size: int | None = None) -> list[Tensor]:
        """[tokens, 5120] in bf16, on the CPU, for every prompt."""
        c, first, hidden = self.shape, [], []
        for prompt in prompts:
            ids, start = token_ids(self.tokenizer, prompt)
            first.append(start)
            hidden.append(self._embed(ids)[0])  # [L, D]
        n = len(hidden)
        if not n:
            return []
        bs = batch_size if batch_size is not None else (32 if self.device.type == "cuda" else 1)
        bs = max(1, min(bs, n))
        # Sort by sequence length so right-padding waste is minimal (every op in Qwen3.5 is strictly causal,
        # so right-padded tokens never influence valid positions [:L_i]).
        order = sorted(range(n), key=lambda i: hidden[i].shape[0])
        buckets: list[tuple[list[int], list[int], Tensor]] = []
        for start_idx in range(0, n, bs):
            idxs = order[start_idx : start_idx + bs]
            lens = [int(hidden[i].shape[0]) for i in idxs]
            max_l = max(lens)
            buf = torch.zeros((len(idxs), max_l, c.hidden_size), dtype=torch.bfloat16)
            for bi, (orig_i, L) in enumerate(zip(idxs, lens)):
                buf[bi, :L] = hidden[orig_i]
            buckets.append((idxs, lens, buf))
        hidden.clear()

        max_all = max(b[2].shape[1] for b in buckets)
        inverse = 1.0 / c.rope_theta ** (torch.arange(0, c.rotary_dim, 2, dtype=torch.float32, device=self.device) / c.rotary_dim)
        angles = torch.arange(max_all, dtype=torch.float32, device=self.device)[:, None] * inverse
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin = angles.cos(), angles.sin()
        for index in range(self.used_layers):
            layer = self._layer(index)
            for bi, (idxs, lens, buf) in enumerate(buckets):
                L = buf.shape[1]
                out = layer(buf.to(self.device, non_blocking=True), cos[:L], sin[:L]).cpu()
                buckets[bi] = (idxs, lens, out)
            del layer
            progress(index + 1, self.used_layers)

        found: list[Tensor | None] = [None] * n
        for idxs, lens, buf in buckets:
            for bi, (orig_i, L) in enumerate(zip(idxs, lens)):
                found[orig_i] = buf[bi, first[orig_i] : L].clone()
        result = [f for f in found if f is not None]
        if len(result) != n or not all(torch.isfinite(f).all() for f in result):
            raise RuntimeError("The MAGI-2 text encoder returned values that are not finite.")
        return result

    def close(self) -> None:
        self.weights.close()


def text_encoder_path(params: dict) -> Path:
    from latentflow.models.common.downloads import fetch_file
    from latentflow.models.common.text_encoder_source import text_encoder_file

    return Path(text_encoder_file(params, lambda: fetch_file(REPO, "qwen3.5_27b_w4a8_int.safetensors")))
