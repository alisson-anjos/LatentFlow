"""Reproducible document splits and memory-mapped next-token windows."""
from __future__ import annotations

import hashlib
import json
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Corpus:
    train: list[dict]
    validation: list[dict]


def split(rows, field, fraction, seed):
    unique = {}
    for row in rows:
        value = row.get(field)
        if not isinstance(value, str):
            raise ValueError(f"Expected a string in document field {field!r}")
        if value.strip():
            unique.setdefault(value.strip(), {**row, "text": value.strip()})
    docs = [unique[key] for key in sorted(unique)]
    if len(docs) < 2:
        raise ValueError("Provide at least two distinct non-empty documents")
    random.Random(seed).shuffle(docs)
    n = max(1, round(len(docs) * fraction))
    return Corpus(docs[n:], docs[:n])


def fit(docs, vocab):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(docs, trainer=trainer, length=len(docs))
    return tok


@dataclass
class Windows:
    ids: np.ndarray
    tokenizer: object
    length: int
    key: str
    reused: bool

    def __len__(self):
        return (len(self.ids) - 2) // self.length + 1

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.length
        return self.ids[start:start + self.length + 1]

    def batch(self, step, size, device):
        import torch
        # Wrap the last partial batch window across the corpus boundary (after EOS).
        width = min(self.length, len(self.ids) - 1)
        offsets = (step * size + np.arange(size))[:, None] % len(self) * width
        return torch.as_tensor(self.ids[(offsets + np.arange(width + 1)) % len(self.ids)].astype(np.int64),
                               device=device)

    def check(self, model):
        if not hasattr(model, "blueprint"):
            raise ValueError("Use Model Architect with cached token windows")
        bp = model.blueprint
        existing = getattr(model, "tokenizer", None)
        if existing is not None and existing.to_str() != self.tokenizer.to_str():
            raise ValueError("Use the tokenizer saved with this model")
        if bp.modality != "llm" or bp.head.objective != "next_token_ce":
            raise ValueError("Token windows require an LLM with next_token_ce")
        if bp.stem.vocab_size != bp.head.vocab_size or bp.stem.vocab_size < self.tokenizer.get_vocab_size():
            raise ValueError("Match stem and head vocabularies and fit the entire tokenizer")
        if self.length > bp.stem.max_seq_len:
            raise ValueError("Sequence length exceeds model context")


def cache(docs, tok, length, root: Path, stop):
    digest = hashlib.sha256(tok.to_str().encode())
    for doc in docs:
        digest.update(json.dumps(doc, ensure_ascii=False).encode() + b'\n')
    key = digest.hexdigest()
    root.mkdir(exist_ok=True, parents=True)
    file = root / f"{key}.u32"
    reused = file.exists()
    if not reused:
        eos = tok.token_to_id("<|endoftext|>")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            part = Path(tmp) / "tokens"
            with part.open("wb") as stream:
                for doc in docs:
                    if stop():
                        raise InterruptedError("Tokenization stopped")
                    stream.write(np.asarray([*tok.encode(doc).ids, eos], dtype="<u4").tobytes())
            part.replace(file)
    ids = np.memmap(file, dtype="<u4", mode="r")
    if len(ids) < 2 or ids.max() >= tok.get_vocab_size():
        raise ValueError(f"Invalid token cache: {file}")
    return Windows(ids, tok, length, key, reused)
