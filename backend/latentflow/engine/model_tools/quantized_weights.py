"""Loading a model folder that LatentFlow quantized (ComfyUI layout) back into a PyTorch model.

A converted folder keeps the configuration and tokenizer, so the model class is built as usual; its quantized
matrices are stored in packed form under other tensor names, so the loader leaves them unset and :func:`fill`
writes them expanded to the model's precision. Three name forms are matched:

* the parameter's own name (``layers.0.self_attn.q_proj.weight``);
* an expert bank written as ``<bank>.weight`` for ComfyUI's MoEExperts, loaded into the parameter ``<bank>``;
* one matrix per expert (``experts.<e>.gate_proj.weight`` ...) written for a model that fuses them into a bank.

Nothing here imports a model framework; the caller loads the model."""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from torch import nn

from latentflow.engine.model_tools.reader import DenseModel

_PER_EXPERT = re.compile(r"^(?P<bank>.*\.experts)\.(?P<expert>\d+)\.(?P<piece>gate_proj|up_proj|down_proj)\.weight$")


def _shards(folder: Path) -> list[Path]:
    return sorted(Path(folder).glob("*.safetensors"))


def is_quantized(folder: Path) -> bool:
    """True when a model folder holds layers written in ComfyUI's quantized layout."""
    folder = Path(folder)
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        names = json.loads(index.read_text()).get("weight_map", {})
        return any(name.endswith(".comfy_quant") for name in names)
    for shard in _shards(folder):
        with DenseModel(shard) as model:
            if model.markers:
                return True
    return False


def fill(model: nn.Module, folder: Path, device: torch.device | None = None) -> int:
    """Write every quantized matrix of ``folder`` into ``model``, expanded; returns how many were written.
    Raises if one has no parameter to go to, so a model is never left with weights the loader made up.
    ``device`` expands them (a GPU when there is one: far faster than the CPU for expert banks)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = dict(model.named_parameters())
    written, missing = 0, []
    for shard in _shards(folder):
        with DenseModel(shard, device) as source:
            for key in source.names():
                if not source.file.quantized(key):
                    continue
                if _write(params, key, lambda: source.tensor(key, device)):
                    written += 1
                else:
                    missing.append(key)
    if missing:
        raise RuntimeError(f"{len(missing)} quantized tensors of {folder} have no parameter in the model "
                           f"(for example {missing[0]}).")
    return written


def _target(params: dict[str, nn.Parameter], key: str) -> tuple[str, tuple] | None:
    """The parameter a quantized tensor goes to, and the part of it (an index into a fused expert bank)."""
    name = key if key in params else key.removesuffix(".weight")
    if name in params:
        return name, ()
    match = _PER_EXPERT.match(key)
    if match is None:
        return None
    bank, expert = match["bank"], int(match["expert"])
    if match["piece"] == "down_proj":
        name, rows = f"{bank}.down_proj", slice(None)
    else:
        name = f"{bank}.gate_up_proj"
        if name not in params:
            return None
        half = params[name].shape[1] // 2
        rows = slice(0, half) if match["piece"] == "gate_proj" else slice(half, None)
    if name not in params or params[name].dim() != 3:
        return None
    return name, (expert, rows)


def targets(params: dict[str, nn.Parameter], folder: Path) -> set[str]:
    """Names of the parameters :func:`fill` will write: the loader need not initialise them first."""
    found = set()
    for shard in _shards(folder):
        with DenseModel(shard) as source:
            for key in source.names():
                if source.file.quantized(key):
                    hit = _target(params, key)
                    if hit is not None:
                        found.add(hit[0])
    return found


def _write(params: dict[str, nn.Parameter], key: str, value) -> bool:
    hit = _target(params, key)
    if hit is None:
        return False
    name, part = hit
    target = params[name].data[part] if part else params[name].data
    target.copy_(value().to(target.dtype).reshape(target.shape))  # copy_ brings it to the parameter's device
    return True


def hold(model: nn.Module, folder: Path, device: torch.device) -> int:
    """Keep every quantized matrix of ``folder`` packed on ``device`` and expand it only while its module runs.

    A model expanded to bf16 may not fit a GPU its quantized form fits easily (a 35B mixture of experts: about 65 GB
    expanded, 20 GB in W4A8). Each parameter written here is emptied; a hook on its module expands it before the
    module's forward and empties it again after. Move the rest of the model to ``device`` as usual. Returns how many
    tensors are held."""
    from latentflow.models.common.comfy_files import HeldWeight

    params = dict(model.named_parameters())
    held: dict[str, list[tuple[tuple, HeldWeight]]] = {}
    for shard in _shards(folder):
        with DenseModel(shard, device) as source:
            for key in source.names():
                if not source.file.quantized(key):
                    continue
                hit = _target(params, key)
                if hit is None:
                    raise RuntimeError(f"Quantized tensor {key} of {folder} has no parameter in the model.")
                held.setdefault(hit[0], []).append((hit[1], HeldWeight(source.file, key)))
    owners = {name: module for module_name, module in model.named_modules()
              for name in (f"{module_name}.{leaf}" if module_name else leaf
                           for leaf, _ in module.named_parameters(recurse=False))}
    by_module: dict[int, tuple[nn.Module, list]] = {}
    for name, parts in held.items():
        parameter = params[name]
        entry = (parameter, tuple(parameter.shape), parameter.dtype, parts)
        parameter.data = torch.empty(0, dtype=parameter.dtype, device=device)
        module = owners[name]
        by_module.setdefault(id(module), (module, []))[1].append(entry)
    for module, entries in by_module.values():
        module.register_forward_pre_hook(lambda _m, args, kwargs, entries=entries: _expand_into(entries, args, kwargs),
                                         with_kwargs=True)
        module.register_forward_hook(lambda _m, _args, _out, entries=entries: _empty(entries))
    return sum(len(parts) for parts in held.values())


def _routed(args, kwargs, banks: int) -> torch.Tensor | None:
    """The experts a mixture-of-experts forward uses: its integer routing indices (``top_k_index``), if any."""
    for value in (*args, *kwargs.values()):
        if torch.is_tensor(value) and not value.is_floating_point() and value.dtype != torch.bool and value.numel():
            if int(value.max()) < banks:
                return value.unique()
    return None


def _expand_into(entries, args=(), kwargs=None) -> None:
    for parameter, shape, dtype, parts in entries:
        if parameter.numel() == 0:
            device = parts[0][1].value.device
            parameter.data = torch.empty(shape, dtype=dtype, device=device)  # unused experts stay unset
        experts = _routed(args, kwargs or {}, shape[0]) if len(shape) == 3 and len(parts) == 1 and not parts[0][0] \
            else None
        for part, weight in parts:
            if experts is not None:
                parameter.data[experts] = weight.expand(experts).to(dtype).reshape(len(experts), *shape[1:])
                continue
            target = parameter.data[part] if part else parameter.data
            target.copy_(weight.expand().to(dtype).reshape(target.shape))


def _empty(entries) -> None:
    for parameter, _shape, dtype, _parts in entries:
        parameter.data = torch.empty(0, dtype=dtype, device=parameter.device)
