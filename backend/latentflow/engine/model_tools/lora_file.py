"""LoRA files as pairs of matrices per layer, whatever naming they use."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from torch import Tensor

from latentflow.engine.model_tools.reader import plain_name

_PAIRS = ((".lora_down.weight", ".lora_up.weight"), (".lora_A.weight", ".lora_B.weight"))


@dataclass
class LoraLayer:
    down: Tensor
    up: Tensor
    alpha: float

    @property
    def rank(self) -> int:
        return self.down.shape[0]

    @property
    def scale(self) -> float:
        return self.alpha / self.rank


def read_lora(path: Path) -> dict[str, LoraLayer]:
    """Layer name (without ``diffusion_model.`` style prefixes) -> its matrices."""
    from safetensors.torch import load_file

    if not path.is_file() or path.suffix.lower() not in (".safetensors", ".sft"):
        raise RuntimeError(f"LoRA file not found or not a safetensors file: {path}")
    state = load_file(str(path))
    if any(k.endswith(("dora_scale", ".lokr_w1", ".hada_w1_a")) for k in state):
        raise RuntimeError(f"{path.name}: DoRA, LoKr and LoHa files are not supported here, only plain LoRA.")
    layers: dict[str, LoraLayer] = {}
    for down_end, up_end in _PAIRS:
        for key, down in state.items():
            if not key.endswith(down_end):
                continue
            stem = key[: -len(down_end)]
            if stem + up_end not in state:
                raise RuntimeError(f"{path.name}: '{stem}' has no {up_end.strip('.')}.")
            alpha = state.get(f"{stem}.alpha")
            layers[plain_name(stem)] = LoraLayer(down.float(), state[stem + up_end].float(),
                                                 float(alpha) if alpha is not None else float(down.shape[0]))
    if not layers:
        raise RuntimeError(f"{path.name} holds no LoRA layers (lora_down / lora_up or lora_A / lora_B).")
    return layers
