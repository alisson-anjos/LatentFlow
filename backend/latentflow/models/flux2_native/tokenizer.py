"""Prompt tokenisation for the Qwen3 encoder: its chat template and fixed length padding."""

from __future__ import annotations

from pathlib import Path

import torch

MAX_LENGTH = 512
PAD_ID = 151643
TEMPLATE = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Qwen3Tokenizer:
    def __init__(self, tokenizer_json: Path) -> None:
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(tokenizer_json))
        self._tokenizer.no_padding()
        self._tokenizer.no_truncation()

    def __call__(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        ids = self._tokenizer.encode(TEMPLATE.format(prompt=prompt), add_special_tokens=False).ids[:MAX_LENGTH]
        padding = MAX_LENGTH - len(ids)
        mask = [1] * len(ids) + [0] * padding
        return torch.tensor([ids + [PAD_ID] * padding]), torch.tensor([mask])
