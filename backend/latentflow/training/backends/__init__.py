"""Registry of trainable model families. One module per family, loaded only when used."""

from __future__ import annotations

import importlib
from typing import Any

#: model family (as in ``core.arch_specs``) -> (module, class)
FAMILIES: dict[str, tuple[str, str]] = {
    "FLUX.2": ("latentflow.training.backends.flux2_klein", "Flux2KleinBackend"),
    "Qwen-Image-2.1": ("latentflow.training.backends.qwen_image21", "QwenImage21Backend"),
    "MiniMax-H3-Video": ("latentflow.training.backends.minimax_h3_video", "MiniMaxH3VideoBackend"),
    "MiniMax-H3": ("latentflow.training.backends.minimax_h3_image", "MiniMaxH3ImageBackend"),
    "LTX-2.5": ("latentflow.training.backends.ltx2", "Ltx2Backend"),
    "MAGI-2": ("latentflow.training.backends.magi2", "Magi2Backend"),
    "MOSS-Image": ("latentflow.training.backends.moss_image", "MossImageBackend"),
    "Z-Image": ("latentflow.training.backends.z_image", "ZImageBackend"),
    "Ideogram-4": ("latentflow.training.backends.ideogram4", "Ideogram4Backend"),
    "Ideogram-4.6": ("latentflow.training.backends.ideogram4", "Ideogram4_6Backend"),
}


def backend_class(family: str) -> type:
    if family not in FAMILIES:
        raise RuntimeError(f"'{family}' is not implemented yet. Real execution supports: {', '.join(FAMILIES)}.")
    module, name = FAMILIES[family]
    return getattr(importlib.import_module(module), name)


def create_backend(family: str, dit_params: dict[str, Any] | None = None):
    import torch

    return backend_class(family)(dit_params or {}, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
