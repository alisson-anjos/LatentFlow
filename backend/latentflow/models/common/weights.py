"""Loading checkpoints into modules without allocating them twice."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import torch
from torch import nn

from latentflow.core.cancel import check
from latentflow.models.common.comfy_files import ComfyFile, checkpoint_keys


VISION_WEIGHT_PREFIXES = ("model.visual.", "visual.", "model.vision_tower.", "vision_tower.")


def vision_weight_files(source: str) -> list[Path]:
    """Find only the shards that contain a known vision tower, when the checkpoint supplies an index."""
    from latentflow.models.common.downloads import fetch_file, fetch_folder

    path = Path(source).expanduser()
    if path.is_file():
        return [path]
    index_name = "model.safetensors.index.json"
    if path.is_dir():
        index = path / index_name
        if not index.is_file():
            return sorted(path.glob("*.safetensors"))
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import RemoteEntryNotFoundError
        from latentflow.core.hf_auth import hf_token

        try:
            index = Path(hf_hub_download(source, index_name, token=hf_token()))
        except RemoteEntryNotFoundError:
            return sorted(fetch_folder(source, ["*.safetensors"]).glob("*.safetensors"))
    mapping = json.loads(index.read_text())["weight_map"]
    names = sorted({file for name, file in mapping.items() if name.startswith(VISION_WEIGHT_PREFIXES)})
    if not names:
        raise RuntimeError(f"No supported vision tower was found in the checkpoint index for {source}.")
    return [path / name if path.is_dir() else fetch_file(source, name) for name in names]


def vae_weight_files(source: str, default: Callable[[], list[Path]]) -> list[Path]:
    """Use local VAE weights when provided, leaving the model family's defaults lazy."""
    if not source:
        return default()
    path = Path(source).expanduser()
    if path.is_file() and path.suffix.lower() == ".safetensors":
        return [path]
    if path.is_dir():
        folder = path / "vae" if (path / "vae").is_dir() else path
        shards = sorted(file for file in folder.glob("*.safetensors") if file.is_file())
        if shards:
            return shards
    raise RuntimeError(f"VAE weights not found: '{source}'. Select a .safetensors file or its shard directory.")


def load_vae(factory, files, device, dtype, **kwargs) -> nn.Module:
    """Standalone VAE or a checkpoint with an explicit VAE namespace."""
    return build_and_load(factory, files, device, dtype,
                          component_prefixes=("first_stage_model.", "model.first_stage_model.", "vae.", "video_vae."),
                          **kwargs)


def build_and_load(
    factory: Callable[[], nn.Module],
    files: list[Path],
    device: torch.device,
    dtype: torch.dtype,
    prefixes: tuple[str, ...] = (),
    ignore_unused: tuple[str, ...] = (),
    convert: Callable[[str, torch.Tensor], tuple[str, torch.Tensor]] | None = None,
    native: Callable[[str], bool] | None = None,
    keep: tuple[str, ...] = (),
    component_prefixes: tuple[str, ...] = (),
) -> nn.Module:
    """Create the module on the meta device and assign the checkpoint tensors; every parameter must be found.
    Without ``native``, files quantized for ComfyUI are expanded to ``dtype``. With it the caller handles the
    stored tensors itself, and those whose name satisfies ``native`` keep the precision they were stored in.
    ``keep`` (with ``native``) names formats left as stored while every other quantized layer is expanded."""
    from safetensors import safe_open

    with torch.device("meta"):
        model = factory()
    expected = set(model.state_dict())
    state: dict[str, torch.Tensor] = {}
    unused: list[str] = []
    for file in files:
        if native is None or keep:
            source = ComfyFile(file, device, keep)
            keys, read = source.names(), source.tensor
        else:
            handle = safe_open(str(file), framework="pt", device=str(device))
            keys, read = checkpoint_keys(handle), handle.get_tensor
        wrapper = next((p for p in component_prefixes if any(k.startswith(p) for k in keys)), "")
        for key in keys:
            if wrapper and not key.startswith(wrapper):
                continue
            check()  # large checkpoints take minutes to read
            name = key.removeprefix(wrapper)
            for prefix in prefixes:
                name = name.removeprefix(prefix)
            tensor = None
            if convert:
                name, tensor = convert(name, read(key))
            # a converter may split one stored tensor into several: it then returns a list of names
            names = name if isinstance(name, list) else [name]
            if not all(n in expected for n in names):
                unused.extend(n for n in names if n not in expected)
                continue
            if tensor is None:
                tensor = read(key)
            for target, part in zip(names, tensor if isinstance(name, list) else [tensor]):
                if component_prefixes and target in state:
                    raise RuntimeError(f"Duplicate checkpoint tensor {target!r} in {file.name}. Select a single model or its shards.")
                convertible = part.is_floating_point() and not (native and native(target))
                state[target] = part.to(dtype) if convertible else part
    missing = sorted(expected - set(state))
    unused = [u for u in unused if not u.startswith(ignore_unused or ("\0",))]
    if missing or unused:
        raise RuntimeError(f"Checkpoint does not match the model. Missing: {missing[:4]} Unexpected: {unused[:4]}")
    model.load_state_dict(state, assign=True)
    return model.eval().requires_grad_(False)
