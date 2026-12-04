"""A frozen "assistant" LoRA that is active only while training, for example a de-distillation adapter.

It is applied live (a forward hook on each layer) instead of being merged, so pre-quantized weights are not
re-rounded, and it is not part of the exported LoRA."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch
from torch import Tensor, nn

from latentflow.models.common.downloads import fetch_file

_PREFIXES = ("diffusion_model.", "transformer.")


def resolve_adapter(source: str) -> Path:
    """A local file, or ``user/repository/file.safetensors`` on Hugging Face."""
    path = Path(source).expanduser()
    if path.is_file():
        return path
    parts = source.split("/")
    if len(parts) != 3 or not source.endswith(".safetensors"):
        raise RuntimeError(f"Training adapter not found: '{source}' (give a file or user/repository/file.safetensors).")
    return fetch_file("/".join(parts[:2]), parts[2])


def read_adapter(file: Path, *, strict: bool = False) -> dict[str, tuple[Tensor, Tensor, float]]:
    """Layer name -> (down, up, scale). Both common key styles are read."""
    from safetensors.torch import load_file

    state = load_file(str(file))
    layers: dict[str, tuple[Tensor, Tensor, float]] = {}
    consumed = set()
    for key, down in state.items():
        for suffix, up_suffix in ((".lora_A.weight", ".lora_B.weight"), (".lora_down.weight", ".lora_up.weight")):
            if not key.endswith(suffix):
                continue
            stem = key[: -len(suffix)]
            alpha_key = f"{stem}.alpha"
            alpha = state.get(alpha_key)
            up_key = stem + up_suffix
            if up_key not in state:
                raise RuntimeError(f"{file.name}: missing LoRA tensor '{up_key}'.")
            consumed.update((key, up_key, alpha_key))
            name = stem
            for prefix in _PREFIXES:
                name = name.removeprefix(prefix)
            layers[name] = (down, state[up_key], 1.0 if alpha is None else float(alpha) / down.shape[0])
    if strict and state.keys() - consumed:
        raise RuntimeError(f"{file.name}: inference supports standard LoRA weights. Unsupported tensor: {min(state.keys() - consumed)}.")
    if not layers:
        raise RuntimeError(f"No LoRA layers found in {file.name}.")
    return layers


class Assistant:
    def __init__(self, model: nn.Module, file: Path, device: torch.device, weight: float = 1.0, *, strict: bool = False) -> None:
        self.enabled = True
        modules = dict(model.named_modules())
        layers = read_adapter(file, strict=strict)
        unknown = [name for name in layers if not isinstance(modules.get(name), nn.Linear)]
        if unknown:
            raise RuntimeError(f"{file.name} does not fit this model: no layer '{unknown[0]}' ({len(unknown)} unmatched).")
        for name, (down, up, scale) in layers.items():
            module = modules[name]
            if (down.ndim != 2 or up.ndim != 2 or down.shape[1] != module.in_features
                    or up.shape != (module.out_features, down.shape[0])):
                raise RuntimeError(f"{file.name} does not fit this model: wrong size for '{name}'.")
            ref = getattr(module, "stored", None)
            if isinstance(ref, torch.Tensor):
                param_dev = ref.device
            else:
                param_dev = next((t.device for t in (*module.parameters(), *module.buffers())), device)
            target_dev = device if param_dev.type == "cpu" else param_dev
            module.register_forward_hook(self._hook(down.to(target_dev, torch.float32), up.to(target_dev, torch.float32), scale * weight))
        self.layers = len(layers)

    def _hook(self, down: Tensor, up: Tensor, scale: float):
        def add(module: nn.Module, inputs: tuple, output: Tensor) -> Tensor:
            if not self.enabled:
                return output
            update = (inputs[0].float() @ down.t()) @ up.t()
            return output + (update * scale).to(output.dtype)

        return add

    @contextmanager
    def off(self):
        previous, self.enabled = self.enabled, False
        try:
            yield
        finally:
            self.enabled = previous
