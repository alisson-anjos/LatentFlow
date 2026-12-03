"""Hidden states of a Qwen3 / Qwen3-VL language model, optionally with quantized weights.

Layers are read and compressed one at a time, so a model larger than the GPU in full precision still loads
when its quantized size fits.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn

from latentflow.models.common.comfy_files import ComfyFile
from latentflow.models.common.downloads import fetch_folder
from latentflow.models.qwen3_vl.config import TextConfig
from latentflow.models.qwen3_vl.text import LanguageModel, rotary
from latentflow.training.memory.quantize import QUANTIZATIONS, quantize_linear

#: Precision / Quant option of the text encoder node -> quantization (None keeps the compute dtype)
PRECISIONS = {"": None, "bf16": None, "fp16": None, "fp8": "fp8_scaled", "nf4": "nf4 (QLoRA)"}
SUPPORTED = ("qwen3", "qwen3_vl")
PAD = 151643


def config_from(data: dict) -> tuple[TextConfig, tuple[str, ...]]:
    """The text configuration and the tensor name prefixes of the language model."""
    kind = data.get("model_type")
    if kind not in SUPPORTED:
        raise RuntimeError(f"Model type '{kind}' is not implemented yet; supported text encoders: {', '.join(SUPPORTED)}.")
    t = data["text_config"] if kind == "qwen3_vl" else data
    scaling = t.get("rope_scaling") or t.get("rope_parameters") or {}
    head = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
    config = TextConfig(
        vocab_size=t["vocab_size"], hidden_size=t["hidden_size"], intermediate_size=t["intermediate_size"],
        num_layers=t["num_hidden_layers"], num_heads=t["num_attention_heads"], num_kv_heads=t["num_key_value_heads"],
        head_dim=head, rope_theta=float(t.get("rope_theta") or scaling.get("rope_theta", 1_000_000.0)),
        # plain text uses the same position on all three axes, so any split of the head dimension is equivalent
        mrope_section=tuple(scaling.get("mrope_section") or (head // 2, 0, 0)), rms_eps=t.get("rms_norm_eps", 1e-6))
    # single file encoders drop the ``language_model`` level
    prefixes = ("model.language_model.", "model.") if kind == "qwen3_vl" else ("model.",)
    return config, prefixes


class TextFeatureEncoder:
    def __init__(self, model: LanguageModel, tokenizer, device: torch.device) -> None:
        self.model, self.tokenizer, self.device = model, tokenizer, device

    def tokenize(self, text: str, max_length: int) -> tuple[list[int], list[tuple[int, int]]]:
        encoded = self.tokenizer.encode(text)
        return encoded.ids[:max_length] or [PAD], encoded.offsets[:max_length] or [(0, 0)]

    @torch.no_grad()
    def hidden_states(self, ids: list[int]) -> list[Tensor]:
        """Embeddings, the output of every layer but the last, and the normalised final state: one tensor per index."""
        count = len(self.model.layers) + 1
        return [states[0] for states in self.batch_states([ids], range(count))]

    @torch.no_grad()
    def batch_states(self, batch: list[list[int]], indices) -> list[list[Tensor]]:
        return self.batch_states_grad(batch, indices)

    def batch_states_grad(self, batch: list[list[int]], indices) -> list[list[Tensor]]:
        """For each requested index (as in ``hidden_states``, negative counts from the end): one (length, hidden)
        tensor per prompt. Prompts are padded on the right, which a causal model never looks at, and only the
        requested layers are kept."""
        count = len(self.model.layers) + 1
        wanted = [index % count for index in indices]
        length = max(len(ids) for ids in batch)
        tokens = torch.tensor([ids + [0] * (length - len(ids)) for ids in batch], device=self.device)
        x = self.model.embed_tokens(tokens)
        positions = torch.arange(length, device=self.device).expand(3, -1)
        cos, sin = rotary(self.model.config, positions)
        kept = {0: x} if 0 in wanted else {}
        for number, layer in enumerate(self.model.layers, start=1):
            x, _ = layer(x, cos, sin, None)
            if number == count - 1:
                x = self.model.norm(x)
            if number in wanted:
                kept[number] = x
        return [[kept[index][row, : len(ids)] for row, ids in enumerate(batch)] for index in wanted]


def build_language_model(config: TextConfig, files: list[Path], prefixes: tuple[str, ...], device: torch.device,
                         dtype: torch.dtype, quantization: str | None,
                         on_layer: Callable[[int, int], None] | None = None) -> LanguageModel:
    where: dict[str, tuple[ComfyFile, str]] = {}
    for file in files:
        source = ComfyFile(file, device)
        for key in source.names():
            for prefix in prefixes:
                if key.startswith(prefix):
                    where.setdefault(key[len(prefix):], (source, key))
                    break
    stored = {int(name.split(".")[1]) for name in where if name.startswith("layers.")}
    if stored and max(stored) + 1 < config.num_layers:  # an encoder cut after the layer a model reads
        config = replace(config, num_layers=max(stored) + 1)

    with torch.device("meta"):
        model = LanguageModel(config)

    def read(name: str) -> Tensor:
        if name not in where:
            raise RuntimeError(f"Checkpoint does not contain '{name}'.")
        source, key = where[name]
        return source.tensor(key).to(dtype)

    def load(module: nn.Module, path: str) -> None:
        state = {name: read(f"{path}.{name}") for name in module.state_dict()}
        module.load_state_dict(state, assign=True)
        module.eval().requires_grad_(False)

    load(model.embed_tokens, "embed_tokens")
    if "norm.weight" in where:
        load(model.norm, "norm")
    else:  # a cut encoder ends before the final normalisation
        model.norm = nn.Identity()
    for index, layer in enumerate(model.layers):
        load(layer, f"layers.{index}")
        if quantization:
            for owner in list(layer.modules()):
                for name, child in list(owner.named_children()):
                    if type(child) is nn.Linear:
                        setattr(owner, name, quantize_linear(child, quantization, device))
        if on_layer:
            on_layer(index + 1, len(model.layers))
    return model


def load_text_features(source: str, precision: str, device: torch.device,
                       on_layer: Callable[[int, int], None] | None = None) -> TextFeatureEncoder:
    """``source`` is a Hugging Face repository id or a local folder."""
    from tokenizers import Tokenizer

    if precision not in PRECISIONS:
        raise RuntimeError(f"Precision '{precision}' is not supported; use one of {', '.join(p for p in PRECISIONS if p)}.")
    quantization = PRECISIONS[precision]
    assert quantization is None or quantization in QUANTIZATIONS
    folder = Path(source).expanduser()
    if not folder.is_dir():
        folder = fetch_folder(source, ["*.safetensors", "config.json", "tokenizer.json"])
    config, prefixes = config_from(json.loads((folder / "config.json").read_text()))
    cuda = device.type == "cuda"
    dtype = (torch.float16 if precision == "fp16" else torch.bfloat16) if cuda else torch.float32
    model = build_language_model(config, sorted(folder.glob("*.safetensors")), prefixes, device, dtype, quantization, on_layer)
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.no_padding(), tokenizer.no_truncation()
    return TextFeatureEncoder(model, tokenizer, device)
