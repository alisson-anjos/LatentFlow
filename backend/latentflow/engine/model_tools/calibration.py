"""Calibrated (GPTQ) quantization of a language or vision language model that ``transformers`` can load.

The model is loaded on the CPU. One cheap pass replaces every transformer block with a recorder, so each sample's
inputs to every block (masks, position embeddings, per-layer embeddings...) are captured without running the blocks.
Then the blocks are visited in order, one at a time on the GPU: the calibration samples run through the block while
the inputs of each linear layer (and of each expert of a mixture-of-experts layer, for the tokens routed to it) are
gathered, every weight is quantized with GPTQ, the quantized weights are put back, and the samples run through the
block again so the next block sees the outputs of the quantized one.

Weights outside the blocks (embeddings, the vision tower, prediction heads) are not calibrated here; the caller
rounds them as it would without calibration. ``transformers`` is an optional dependency used only to run the model,
never with remote code."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn

from latentflow.core.cancel import check
from latentflow.engine.model_tools.gptq import Hessian, gptq, rotate_hessian
from latentflow.engine.model_tools.grids import Grid, Stored
from latentflow.models.common.convrot import rotate_groups

DEFAULT_DATA = "Salesforce/wikitext"
_DEFAULT_FILE = "wikitext-2-raw-v1/train-00000-of-00001.parquet"


@dataclass
class CalibrationSettings:
    data: str = DEFAULT_DATA  # a .txt / .jsonl / .parquet file, a folder of them, or a Hugging Face dataset id
    samples: int = 128
    tokens: int = 512
    damping: float = 0.01
    seed: int = 0


@dataclass
class Calibrated:
    stored: Stored
    error: float  # relative change of the layer's outputs on the calibration inputs
    shape: tuple = ()  # the parameter's shape, to recognise its tensor in the checkpoint


# ---------------------------------------------------------------------------------------------- calibration text


def _texts_from_file(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return [part for part in path.read_text(errors="ignore").split("\n\n") if part.strip()]
    if suffix in (".jsonl", ".json"):
        import json

        lines = path.read_text(errors="ignore").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()] if suffix == ".jsonl" else json.loads(path.read_text())
        return [str(row.get("text") or row.get("content") or "") if isinstance(row, dict) else str(row) for row in rows]
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        column = "text" if "text" in table.column_names else table.column_names[0]
        return [str(value) for value in table.column(column).to_pylist() if value]
    return []


def calibration_texts(data: str, resolve: Callable[[str], Path] = Path) -> list[str]:
    """Texts from a local file or folder, or from a Hugging Face dataset (its parquet files)."""
    text = (data or DEFAULT_DATA).strip()
    path = resolve(text)
    files: list[Path] = []
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.suffix.lower() in (".txt", ".jsonl", ".json", ".parquet"))
    else:
        from huggingface_hub import hf_hub_download, list_repo_files

        if text == DEFAULT_DATA:
            names = [_DEFAULT_FILE]
        else:
            names = [n for n in list_repo_files(text, repo_type="dataset") if n.endswith((".parquet", ".jsonl", ".txt"))
                     and "train" in n][:4] or [n for n in list_repo_files(text, repo_type="dataset")
                                               if n.endswith((".parquet", ".jsonl", ".txt"))][:4]
        files = [Path(hf_hub_download(text, name, repo_type="dataset")) for name in names]
    texts = [t for f in files for t in _texts_from_file(f) if t.strip()]
    if not texts:
        raise RuntimeError(f"Calibration: no text found in '{text}' (give .txt, .jsonl or .parquet files, or a dataset id).")
    return texts


def calibration_samples(tokenizer, texts: list[str], settings: CalibrationSettings) -> list[Tensor]:
    """``samples`` windows of ``tokens`` token ids drawn from the texts joined together."""
    rng = random.Random(settings.seed)
    texts = texts[:]
    rng.shuffle(texts)
    ids: list[int] = []
    for text in texts:
        ids += tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) >= settings.samples * settings.tokens * 2:
            break
    if len(ids) < settings.tokens:
        raise RuntimeError(f"Calibration: the text holds {len(ids)} tokens, fewer than one sample of {settings.tokens}.")
    starts = [rng.randrange(0, len(ids) - settings.tokens + 1) for _ in range(settings.samples)]
    return [torch.tensor([ids[s:s + settings.tokens]]) for s in starts]


# ---------------------------------------------------------------------------------------------- model plumbing


class _Stop(Exception):
    pass


class _Recorder(nn.Module):
    """Stands in for a block: keeps the inputs it is called with and passes the hidden states through unchanged."""

    def __init__(self, calls: list, first: bool, last: bool) -> None:
        super().__init__()
        self.calls, self.first, self.last = calls, first, last

    def forward(self, *args, **kwargs):
        hidden = _hidden_of(args, kwargs)
        # only the first block's hidden states are real; later blocks get the previous block's outputs
        self.calls.append((args, kwargs) if self.first else _with_hidden(args, kwargs, None))
        if self.last:
            raise _Stop
        return hidden


def _move(value, device: torch.device):
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, (tuple, list)):
        return type(value)(_move(item, device) for item in value)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    return value


def _with_hidden(args: tuple, kwargs: dict, hidden: Tensor) -> tuple[tuple, dict]:
    if args:
        return (hidden, *args[1:]), kwargs
    return args, {**kwargs, "hidden_states": hidden}


def _hidden_of(args: tuple, kwargs: dict) -> Tensor:
    return args[0] if args else kwargs["hidden_states"]


def _output_hidden(output) -> Tensor:
    return output[0] if isinstance(output, (tuple, list)) else output


def _blocks(model) -> tuple[nn.Module, str, list[nn.Module]]:
    from latentflow.vlm.features import _decoder_layers

    found = _decoder_layers(model)
    if found is None:
        raise RuntimeError("Calibration: this model has no transformer block list that LatentFlow recognises.")
    owner, name = found
    return owner, name, list(getattr(owner, name))


def from_pretrained(factory, source, dtype: torch.dtype, packed_on: torch.device | None = None):
    """``factory.from_pretrained`` that also reads a folder LatentFlow quantized: its float tensors load as usual,
    the packed matrices are skipped by the loader and written expanded by :func:`quantized_weights.fill`.
    ``packed_on``: keep them packed on that device instead, expanded only while their layer runs
    (:func:`quantized_weights.hold`); the caller moves the rest of the model there."""
    from latentflow.engine.model_tools import quantized_weights

    folder = Path(source)
    if folder.is_file() and folder.suffix == ".safetensors":  # one quantized file: its base model's configuration
        folder = source = quantized_weights.single_file_folder(folder)
    if not (folder.is_dir() and quantized_weights.is_quantized(folder)):
        return factory.from_pretrained(source, trust_remote_code=False, dtype=dtype)
    from transformers import PreTrainedModel

    original = getattr(PreTrainedModel, "_initialize_missing_keys", None)
    if original is None:  # another transformers version: initialised, then overwritten (slower, same result)
        model = factory.from_pretrained(source, trust_remote_code=False, dtype=dtype, ignore_mismatched_sizes=True)
        _write_quantized(model, folder, packed_on)
        return model

    def skip_filled(model, *args, **kwargs):  # the loader would fill them with random values first: tens of GB for MoE
        params = dict(model.named_parameters())
        for name in quantized_weights.targets(params, folder):
            params[name]._is_hf_initialized = True
        return original(model, *args, **kwargs)

    PreTrainedModel._initialize_missing_keys = skip_filled
    try:
        model = factory.from_pretrained(source, trust_remote_code=False, dtype=dtype, ignore_mismatched_sizes=True)
    finally:
        PreTrainedModel._initialize_missing_keys = original
    _write_quantized(model, folder, packed_on)
    return model


def _write_quantized(model, folder: Path, packed_on: torch.device | None) -> None:
    from latentflow.engine.model_tools import quantized_weights

    if packed_on is None:
        quantized_weights.fill(model, folder)
    else:
        quantized_weights.hold(model, folder, packed_on)


def load_model(source: Path):
    """The model and its tokenizer, on the CPU in bfloat16, without running code from the repository."""
    try:
        from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Calibration runs the model with the optional package transformers "
                           "(pip install transformers).") from exc
    try:
        config = AutoConfig.from_pretrained(source, trust_remote_code=False)
    except (KeyError, ValueError) as exc:
        raise RuntimeError(f"Calibration: the installed transformers cannot run this model ({exc}). "
                           "Update transformers, or quantize without calibration.") from exc
    # the head class keeps parameter names equal to the checkpoint's; a bare model is the last resort
    factories = ([AutoModelForImageTextToText] if getattr(config, "vision_config", None) is not None else []) \
        + [AutoModelForCausalLM, AutoModel]
    for factory in factories:
        try:
            model = from_pretrained(factory, source, torch.bfloat16)
            break
        except ValueError:  # this class does not take the configuration: try the next one
            continue
    else:
        raise RuntimeError(f"Calibration: transformers has no model class for {source}.")
    model = model.eval().requires_grad_(False)
    from latentflow.vlm.features import _fast_tokenizer

    try:  # the repository's tokenizer, or its standard tokenizer-compat one when the main one needs remote code
        tokenizer = _fast_tokenizer(str(source))
    except RuntimeError as exc:
        raise RuntimeError(f"Calibration: no usable tokenizer in {source} ({exc}).") from exc
    return model, tokenizer


# ---------------------------------------------------------------------------------------------- the per-block work


class _Target:
    """One weight to calibrate: a linear layer's [N, K] weight or an expert bank's [E, N, K] parameter."""

    def __init__(self, name: str, parameter: nn.Parameter, grid: Grid, device: torch.device) -> None:
        self.name, self.parameter, self.grid = name, parameter, grid
        features = parameter.shape[-1]
        count = parameter.shape[0] if parameter.dim() == 3 else 1
        self.hessians = [Hessian(features, device) for _ in range(count)]


def _expert_banks(module: nn.Module) -> tuple[nn.Parameter, nn.Parameter] | None:
    """``gate_up_proj`` [E, 2I, H] and ``down_proj`` [E, H, I] of a transformers experts module, if it has them."""
    gate_up, down = getattr(module, "gate_up_proj", None), getattr(module, "down_proj", None)
    if not isinstance(gate_up, nn.Parameter) or not isinstance(down, nn.Parameter) or gate_up.dim() != 3 \
            or down.dim() != 3 or not hasattr(module, "act_fn"):
        return None
    if gate_up.shape[1] != 2 * down.shape[2] or gate_up.shape[2] != down.shape[1]:
        return None  # not stored as [E, out, in]
    return gate_up, down


def _record_experts(module: nn.Module, gate_up_target: _Target | None, down_target: _Target | None):
    """A pre-hook that adds the routed tokens of every expert to its Hessians."""

    def hook(_module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        index = args[1] if len(args) > 1 else kwargs.get("top_k_index")
        if index is None:
            return
        hidden = hidden.reshape(-1, hidden.shape[-1])
        index = index.reshape(hidden.shape[0], -1)
        gate_up, down = module.gate_up_proj, module.down_proj
        for expert in torch.unique(index).tolist():
            if expert < 0 or expert >= gate_up.shape[0]:
                continue
            tokens = hidden[(index == expert).any(-1)]
            if gate_up_target is not None:
                gate_up_target.hessians[expert].add(tokens)
            if down_target is not None:
                gate, up = nn.functional.linear(tokens, gate_up[expert]).chunk(2, dim=-1)
                down_target.hessians[expert].add(module.act_fn(gate) * up)

    return hook


def _output_change(weight: Tensor, quantized: Tensor, hessian: Tensor) -> tuple[float, float]:
    """``tr ΔHΔᵀ`` and ``tr WHWᵀ``: how much a layer's outputs move on the calibration inputs, and their size."""
    weight, delta = weight.float(), quantized.float() - weight.float()
    change = torch.einsum("...nk,...kl,...nl->", delta, hessian, delta)
    size = torch.einsum("...nk,...kl,...nl->", weight, hessian, weight)
    return float(change), float(size)


def output_error(weight: Tensor, quantized: Tensor, hessian: Tensor) -> float:
    """How much a layer's outputs move on the calibration inputs, relative to their size: √(tr ΔHΔᵀ / tr WHWᵀ)."""
    change, size = _output_change(weight, quantized, hessian)
    return max(change, 0.0) ** 0.5 / max(size, 1e-30) ** 0.5


def _experts_per_pass(features: int, rows: int, device: torch.device) -> int:
    """How many experts of a bank GPTQ solves together: their Hessians and the solver's copies of them must fit in
    about half of the free memory (a bank of 256 experts with 2048 inputs needs over 30 GB in one pass)."""
    if device.type != "cuda":
        return 64
    free, _total = torch.cuda.mem_get_info(device)
    per_expert = 6 * features * features * 4 + 5 * rows * features * 4  # Hessian copies + weight, work, result
    return max(1, int(0.5 * free // per_expert))


#: embedding tables larger than this stay on the CPU while their block runs (Qwen4's n-gram table is about 40 GB)
_LARGE_TABLE = 1 << 30


def large_tables(module: nn.Module) -> list[nn.Embedding]:
    """Embedding tables of ``module`` too large to be worth a GPU: they are only looked up, a few rows per token."""
    return [m for m in module.modules() if isinstance(m, nn.Embedding)
            and m.weight.numel() * m.weight.element_size() > _LARGE_TABLE]


def place_block(block: nn.Module, device: torch.device) -> list:
    """Move ``block`` to ``device`` except its large embedding tables, which are only looked up: they stay on the
    CPU, their indices go there and the rows they return come back. Returns the hooks to remove afterwards."""
    tables = large_tables(block)
    if not tables or device.type == "cpu":
        block.to(device)
        return []
    kept = {id(m) for m in tables}
    for module in block.modules():
        if id(module) in kept:
            continue
        for parameter in module.parameters(recurse=False):
            parameter.data = parameter.data.to(device)
        for name, buffer in list(module.named_buffers(recurse=False)):
            module._buffers[name] = buffer.to(device)
    hooks = []
    for table in tables:
        hooks.append(table.register_forward_pre_hook(
            lambda _m, args: tuple(a.cpu() if torch.is_tensor(a) else a for a in args)))
        hooks.append(table.register_forward_hook(lambda _m, _args, out, target=device: out.to(target)))
    return hooks


def _quantize_target(target: _Target, settings: CalibrationSettings) -> Calibrated:
    weight = target.parameter.detach().float()
    stacked = weight.dim() == 3
    rotation = target.grid.rotation
    basis = rotate_groups(weight, rotation) if rotation else weight
    target.grid.fit(basis.reshape(-1, basis.shape[-1]))  # scales and codebook from the whole bank
    if not stacked:
        hessian = target.hessians[0].matrix
        chosen = gptq(basis, rotate_hessian(hessian, rotation) if rotation else hessian, target.grid,
                      damping=settings.damping)
    else:  # experts in passes that fit in memory; each pass rounds with its own rows of the grid
        experts, rows, features = weight.shape
        chosen = torch.empty_like(basis)
        step = _experts_per_pass(features, rows, weight.device)
        for first in range(0, experts, step):
            last = min(experts, first + step)
            hessian = torch.stack([h.matrix for h in target.hessians[first:last]])
            if rotation:
                hessian = rotate_hessian(hessian, rotation)
            chosen[first:last] = gptq(basis[first:last], hessian, target.grid, damping=settings.damping,
                                      rows=slice(first * rows, last * rows))
            del hessian
    stored = target.grid.store(chosen.reshape(-1, chosen.shape[-1]))
    if stacked:
        experts = weight.shape[0]
        stored.tensors = {key: (value.reshape(experts, -1, *value.shape[1:]) if value.dim() >= 1
                                and value.shape[0] == chosen.shape[0] * chosen.shape[1] else value)
                          for key, value in stored.tensors.items()}
        stored.description = {**stored.description, "num_experts": experts}
    back = rotate_groups(chosen, rotation) if rotation else chosen
    del basis, chosen
    change = size = 0.0
    for index, hessian in enumerate(target.hessians):  # one expert (or the one matrix) at a time
        moved, total = _output_change(weight[index] if stacked else weight, back[index] if stacked else back,
                                      hessian.matrix)
        change, size = change + moved, size + total
    target.parameter.data.copy_(back.to(target.parameter.dtype))
    # kept until the files are written: in CPU memory, or a 35B model's packed weights (about 20 GB) fill the GPU
    stored = Stored({suffix: tensor.cpu() for suffix, tensor in stored.tensors.items()}, stored.description)
    return Calibrated(stored, max(change, 0.0) ** 0.5 / max(size, 1e-30) ** 0.5, tuple(weight.shape))


def calibrate(source: Path, grid_for: Callable[[str, Tensor], Grid | None], settings: CalibrationSettings,
              device: torch.device, progress: Callable[[int, int], None] | None = None,
              resolve: Callable[[str], Path] = Path, loaded: tuple | None = None,
              note: Callable[[str], None] | None = None) -> dict[str, Calibrated]:
    """GPTQ every block weight ``grid_for(name, weight)`` gives a grid for. Keys are the model's parameter names.
    ``loaded``: an already loaded (model, tokenizer); its block weights are replaced by the quantized ones.
    ``progress`` counts layers (the total is estimated from the first block); ``note`` gets one line per block."""
    import time

    note = note or (lambda _text: None)
    note("GPTQ: loading the model")
    model, tokenizer = loaded or load_model(source)
    samples = calibration_samples(tokenizer, calibration_texts(settings.data, resolve), settings)
    owner, attribute, blocks = _blocks(model)
    calls: list[list] = [[] for _ in blocks]
    setattr(owner, attribute, nn.ModuleList([_Recorder(calls[i], i == 0, i == len(blocks) - 1) for i in range(len(blocks))]))
    try:
        with torch.no_grad():
            for ids in samples:
                check()
                try:
                    model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
                except _Stop:
                    pass
    finally:
        setattr(owner, attribute, nn.ModuleList(blocks))
    names = {id(p): n for n, p in model.named_parameters()}
    hidden = [_hidden_of(*call).to(device) for call in calls[0]]
    results: dict[str, Calibrated] = {}
    note(f"GPTQ: {len(samples)} samples recorded, calibrating {len(blocks)} blocks")
    done, total, started = 0, 0, time.monotonic()
    for number, block in enumerate(blocks):
        check()
        placed = place_block(block, device)
        targets: list[_Target] = []
        hooks = []
        for module in block.modules():
            banks = _expert_banks(module)
            if banks is not None:
                bank_targets = []
                for parameter in banks:
                    grid = grid_for(names[id(parameter)], parameter)
                    bank_targets.append(_Target(names[id(parameter)], parameter, grid, device) if grid else None)
                targets += [t for t in bank_targets if t is not None]
                if any(bank_targets):
                    hooks.append(module.register_forward_pre_hook(_record_experts(module, *bank_targets), with_kwargs=True))
            elif isinstance(module, nn.Linear):
                grid = grid_for(names[id(module.weight)], module.weight)
                if grid is not None:
                    target = _Target(names[id(module.weight)], module.weight, grid, device)
                    targets.append(target)
                    hooks.append(module.register_forward_pre_hook(
                        lambda _m, args, t=target: t.hessians[0].add(args[0])))
        total = max(total, done + len(targets) * (len(blocks) - number))
        with torch.no_grad():
            for index, call in enumerate(calls[number]):
                args, kwargs = _with_hidden(*_move(call, device), hidden[index])
                block(*args, **kwargs)
            for hook in hooks:
                hook.remove()
            for target in targets:
                check()
                results[target.name] = _quantize_target(target, settings)
                target.hessians = []
                done += 1
                if progress:
                    progress(done, max(total, done))
            for index, call in enumerate(calls[number]):  # the next block sees the quantized block's outputs
                args, kwargs = _with_hidden(*_move(call, device), hidden[index])
                hidden[index] = _output_hidden(block(*args, **kwargs))
        for hook in placed:
            hook.remove()
        block.to("cpu")
        torch.cuda.empty_cache() if device.type == "cuda" else None
        elapsed = time.monotonic() - started
        errors = [results[t.name].error for t in targets]
        left = elapsed / (number + 1) * (len(blocks) - number - 1)
        note(f"GPTQ: block {number + 1}/{len(blocks)}, {len(targets)} layers, mean output error "
             f"{sum(errors) / max(1, len(errors)):.2%} | {elapsed / 60:.1f} min, about {left / 60:.0f} min left")
    return results
