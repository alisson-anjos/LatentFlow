"""The Qwen chat format with picture placeholders."""

from __future__ import annotations

from pathlib import Path

from latentflow.models.qwen3_vl.config import IMAGE_TOKEN, VISION_END, VISION_START


class QwenVLTokenizer:
    def __init__(self, tokenizer_json: Path) -> None:
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(tokenizer_json))
        self._tokenizer.no_padding()
        self._tokenizer.no_truncation()

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=True)

    def chat(self, picture_tokens: list[int], text: str, system: str = "") -> list[int]:
        """One user turn: the pictures first, then the text; ends where the answer begins."""
        ids = self.encode(f"<|im_start|>system\n{system}<|im_end|>\n") if system else []
        ids += self.encode("<|im_start|>user\n")
        for count in picture_tokens:
            ids += [VISION_START, *([IMAGE_TOKEN] * count), VISION_END]
        return ids + self.encode(f"{text}<|im_end|>\n<|im_start|>assistant\n")
