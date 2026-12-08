"""Pure-PyTorch SAM 3 / SAM 3.1 Language Backbone feature extractor for Plato's Key calibration.

Loads ONLY `detector.backbone.language_backbone` (~350 MB) from a SAM 3 / SAM 3.1 `.safetensors`
checkpoint (e.g. `sam3.1_multiplex_fp16.safetensors`) with zero external model libraries:
  - 24-layer OpenCLIP GELU Transformer (`hidden_size=1024`, `16` heads, `max_pos=32`, `vocab=49408`)
  - Final LayerNorm (`ln_final`, `1024d`)
  - Optional Fusion Encoder projection (`resizer`: `Linear(1024 -> 256)`), accessible via layer index `25` or `-2`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

_PREFIX = "detector.backbone.language_backbone."
_MARKER = f"{_PREFIX}encoder.token_embedding.weight"
_CLIP_TOKENIZER_CANDIDATES = (
    "openai/clip-vit-large-patch14",
    "openai/clip-vit-base-patch32",
)


def is_sam3_checkpoint(source: str | Path) -> bool:
    """Return True if `source` is a local `.safetensors` file containing SAM 3/3.1's language_backbone."""
    p = Path(source).expanduser()
    if not p.is_file() or p.suffix != ".safetensors":
        return False
    try:
        with safe_open(str(p), framework="pt", device="cpu") as f:
            return _MARKER in f.keys()
    except Exception:
        return False


class _Sam3ResBlock(nn.Module):
    def __init__(self, dim: int = 1024, num_heads: int = 16) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.ln_1 = nn.LayerNorm(dim, eps=1e-5)
        self.in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * dim))
        self.out_proj = nn.Linear(dim, dim)
        self.ln_2 = nn.LayerNorm(dim, eps=1e-5)
        self.c_fc = nn.Linear(dim, dim * 4)
        self.c_proj = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln_1(x)
        B, S, D = h.shape
        qkv = F.linear(h, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        a = a.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.out_proj(a)
        x = x + self.c_proj(F.gelu(self.c_fc(self.ln_2(x))))
        return x


class Sam3LanguageBackbone(nn.Module):
    """Exact pure-PyTorch mirror of SAM 3.1's `detector.backbone.language_backbone`."""

    def __init__(self, vocab_size: int = 49408, max_pos: int = 32, dim: int = 1024, num_layers: int = 24, num_heads: int = 16, out_dim: int = 256) -> None:
        super().__init__()
        self.max_pos = max_pos
        self.dim = dim
        self.out_dim = out_dim
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.positional_embedding = nn.Parameter(torch.empty(max_pos, dim))
        self.resblocks = nn.ModuleList([_Sam3ResBlock(dim, num_heads) for _ in range(num_layers)])
        self.ln_final = nn.LayerNorm(dim, eps=1e-5)
        self.resizer = nn.Linear(dim, out_dim)

    def load_from_safetensors(self, path: Path) -> None:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            self.token_embedding.weight.data.copy_(f.get_tensor(f"{_PREFIX}encoder.token_embedding.weight"))
            self.positional_embedding.data.copy_(f.get_tensor(f"{_PREFIX}encoder.positional_embedding"))
            self.ln_final.weight.data.copy_(f.get_tensor(f"{_PREFIX}encoder.ln_final.weight"))
            self.ln_final.bias.data.copy_(f.get_tensor(f"{_PREFIX}encoder.ln_final.bias"))
            if f"{_PREFIX}resizer.weight" in keys:
                self.resizer.weight.data.copy_(f.get_tensor(f"{_PREFIX}resizer.weight"))
                self.resizer.bias.data.copy_(f.get_tensor(f"{_PREFIX}resizer.bias"))
            for i, blk in enumerate(self.resblocks):
                bp = f"{_PREFIX}encoder.transformer.resblocks.{i}."
                blk.ln_1.weight.data.copy_(f.get_tensor(f"{bp}ln_1.weight"))
                blk.ln_1.bias.data.copy_(f.get_tensor(f"{bp}ln_1.bias"))
                blk.in_proj_weight.data.copy_(f.get_tensor(f"{bp}attn.in_proj_weight"))
                blk.in_proj_bias.data.copy_(f.get_tensor(f"{bp}attn.in_proj_bias"))
                blk.out_proj.weight.data.copy_(f.get_tensor(f"{bp}attn.out_proj.weight"))
                blk.out_proj.bias.data.copy_(f.get_tensor(f"{bp}attn.out_proj.bias"))
                blk.ln_2.weight.data.copy_(f.get_tensor(f"{bp}ln_2.weight"))
                blk.ln_2.bias.data.copy_(f.get_tensor(f"{bp}ln_2.bias"))
                blk.c_fc.weight.data.copy_(f.get_tensor(f"{bp}mlp.c_fc.weight"))
                blk.c_fc.bias.data.copy_(f.get_tensor(f"{bp}mlp.c_fc.bias"))
                blk.c_proj.weight.data.copy_(f.get_tensor(f"{bp}mlp.c_proj.weight"))
                blk.c_proj.bias.data.copy_(f.get_tensor(f"{bp}mlp.c_proj.bias"))

    @torch.no_grad()
    def forward_hidden(self, input_ids: torch.Tensor) -> list[torch.Tensor]:
        B, S = input_ids.shape
        x = self.token_embedding(input_ids) + self.positional_embedding[:S].unsqueeze(0)
        # Causal attention mask matching CLIP / SAM 3.1 text encoder
        causal = torch.triu(torch.full((S, S), float("-inf"), device=x.device, dtype=x.dtype), diagonal=1)
        states: list[torch.Tensor] = [x]
        for blk in self.resblocks:
            x = blk(x, causal)
            states.append(x)
        x_final = self.ln_final(x)
        states[-1] = x_final  # index 24 (and -1 if resizer not requested): 1024d encoder output
        states.append(self.resizer(x_final))  # index 25: 256d resizer output entering SAM 3.1 Fusion Encoder
        return states


def _load_clip_fast_tokenizer():
    """Load standard 49408-vocab CLIP BPE tokenizer via `tokenizers` (zero `transformers` dependency)."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    last_err = None
    for repo in _CLIP_TOKENIZER_CANDIDATES:
        try:
            tok_file = hf_hub_download(repo, "tokenizer.json")
            return Tokenizer.from_file(tok_file)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not load fast CLIP BPE tokenizer for SAM 3.1 ({last_err}).")


class Sam3TextFeatures:
    """Drop-in feature extractor matching `TransformersFeatures` for `platos_key_engine.py`."""

    def __init__(self, checkpoint_path: str | Path, precision: str = "bf16", device: torch.device | str = "cuda") -> None:
        self.path = Path(checkpoint_path).expanduser().resolve()
        self.device = torch.device(device)
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(precision, torch.bfloat16)
        self.tokenizer = _load_clip_fast_tokenizer()
        self.pad_id = 49407

        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            tok_shape = f.get_slice(_MARKER).get_shape()
            pos_shape = f.get_slice(f"{_PREFIX}encoder.positional_embedding").get_shape()
            res_shape = f.get_slice(f"{_PREFIX}resizer.weight").get_shape() if f"{_PREFIX}resizer.weight" in f.keys() else (256, tok_shape[1])
            blocks = sorted({int(k.split("resblocks.")[1].split(".")[0]) for k in f.keys() if "language_backbone.encoder.transformer.resblocks." in k})

        self.max_pos = int(pos_shape[0])
        self.model = Sam3LanguageBackbone(
            vocab_size=int(tok_shape[0]),
            max_pos=self.max_pos,
            dim=int(tok_shape[1]),
            num_layers=len(blocks),
            num_heads=max(1, int(tok_shape[1]) // 64),
            out_dim=int(res_shape[0]),
        )
        self.model.load_from_safetensors(self.path)
        self.model.to(device=self.device, dtype=self.dtype).eval()

    def tokenize(self, prompt: str, max_length: int = 32) -> tuple[list[int], list[tuple[int, int]]]:
        lim = min(max(4, int(max_length)), self.max_pos)
        self.tokenizer.enable_truncation(max_length=lim)
        enc = self.tokenizer.encode(prompt, add_special_tokens=True)
        return list(enc.ids), [(int(a), int(b)) for a, b in enc.offsets]

    @torch.no_grad()
    def batch_states(self, ids_list: Sequence[Sequence[int]], layer_indices: Sequence[int]) -> list[torch.Tensor]:
        max_len = min(self.max_pos, max(len(ids) for ids in ids_list))
        padded = [list(ids[:max_len]) + [self.pad_id] * max(0, max_len - len(ids)) for ids in ids_list]
        input_ids = torch.tensor(padded, dtype=torch.long, device=self.device)
        all_states = self.model.forward_hidden(input_ids)
        # Note: index -1 maps to 1024d `ln_final` (all_states[24]); index 25 maps to 256d `resizer` (all_states[25])
        encoder_states = all_states[:-1]
        out: list[torch.Tensor] = []
        for idx in layer_indices:
            if idx == len(encoder_states):  # explicit 25 -> 256d resizer output!
                out.append(all_states[-1])
            else:
                out.append(encoder_states[idx])
        return out
