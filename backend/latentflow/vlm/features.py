"""Optional frozen text feature extraction for Plato's Key calibration.

Runs any model ``transformers`` can load, for encoders that have no native PyTorch port. Placement is
plain PyTorch: no accelerate, no device maps. Blocks past the deepest requested layer are dropped, and
blocks that do not fit on the GPU stay on the CPU and run there.
"""

from __future__ import annotations

from pathlib import Path

import torch

#: some repositories ship a tokenizer that needs remote code, plus a standard one in this folder
COMPAT_TOKENIZER_FOLDERS = ("tokenizer-compat",)
CPU = torch.device("cpu")


def _fast_tokenizer(source: str):
    """A fast tokenizer with character offsets, never running code from the repository."""
    from transformers import AutoTokenizer

    tried: list[str] = []
    for subfolder in ("", *COMPAT_TOKENIZER_FOLDERS):
        try:
            tokenizer = AutoTokenizer.from_pretrained(source, subfolder=subfolder, trust_remote_code=False, use_fast=True)
        except Exception as exc:  # noqa: BLE001 - a missing folder or a remote-code tokenizer: try the next one
            tried.append(f"{subfolder or 'root'}: {type(exc).__name__}")
            continue
        if not tokenizer.is_fast:
            tried.append(f"{subfolder or 'root'}: not a fast tokenizer")
        elif not tokenizer("a calibration probe")["input_ids"]:
            # a folder without tokenizer files can still yield an empty tokenizer: never calibrate on no tokens
            tried.append(f"{subfolder or 'root'}: produces no tokens")
        else:
            return tokenizer
    raise RuntimeError(f"Plato's Key requires a fast tokenizer with character offsets ({'; '.join(tried)}).")


def _decoder_layers(model) -> tuple[torch.nn.Module, str] | None:
    """The module holding the transformer blocks and the attribute name of their list (None if not found)."""
    decoder = model.get_decoder() if hasattr(model, "get_decoder") else model
    backbone = getattr(model, "model", model)
    for candidate in (decoder, getattr(backbone, "language_model", None), backbone):
        if isinstance(getattr(candidate, "layers", None), torch.nn.ModuleList):
            return candidate, "layers"
    return None


def keep_layers(model, layer_indices) -> int:
    """Drop the blocks after the deepest requested layer: they are never needed for the features.

    ``hidden_states[k]`` is the output of block ``k - 1`` and the last entry is taken after the final norm,
    so one block more than the deepest index is kept and every requested entry keeps its full-model value.
    Returns the number of blocks kept, or 0 when the model has no recognisable block list (nothing is dropped).
    """
    found = _decoder_layers(model)
    if found is None:
        return 0
    decoder, name = found
    blocks = getattr(decoder, name)
    if not layer_indices or min(layer_indices) < 0:
        return len(blocks)  # negative indices count from the end: every block is needed
    keep = max(layer_indices) + 1
    if keep >= len(blocks):
        return len(blocks)
    setattr(decoder, name, torch.nn.ModuleList(list(blocks)[:keep]))
    config = getattr(decoder, "config", None)
    if config is not None:
        config.num_hidden_layers = keep
        if isinstance(getattr(config, "layer_types", None), list):
            config.layer_types = config.layer_types[:keep]
    return keep


def _move(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, (tuple, list)):
        return type(value)(_move(item, device) for item in value)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    return value


def _nbytes(module: torch.nn.Module) -> int:
    """Bytes a module takes on the GPU: large embedding tables stay on the CPU (see ``calibration.place_block``)."""
    from latentflow.engine.model_tools.calibration import large_tables

    kept = {id(p) for table in large_tables(module) for p in table.parameters()}
    return sum(p.numel() * p.element_size() for p in module.parameters() if id(p) not in kept)


def place(model, device: torch.device, budget: int) -> int:
    """Move ``model`` to ``device`` within ``budget`` bytes; blocks past it stay on the CPU and run there.

    Hooks carry the activations into each CPU block and its output back to ``device``. Returns the number of
    blocks left on the CPU. A model without a recognisable block list moves to ``device`` whole.
    """
    found = _decoder_layers(model)
    if found is None:
        model.to(device)
        return 0
    decoder, name = found
    blocks = list(getattr(decoder, name))
    in_blocks = {id(p) for block in blocks for p in block.parameters()}
    budget -= sum(p.numel() * p.element_size() for p in model.parameters() if id(p) not in in_blocks)
    inner = {id(m) for block in blocks for m in block.modules()}
    for module in model.modules():  # everything outside the blocks goes to the GPU now; blocks follow below
        if id(module) in inner:
            continue
        for key, param in module.named_parameters(recurse=False):
            param.data = param.data.to(device)
        for key, buffer in module.named_buffers(recurse=False):
            if buffer is not None:
                module._buffers[key] = buffer.to(device)
    on_cpu = 0
    for block in blocks:
        size = _nbytes(block)
        if on_cpu == 0 and size <= budget:
            from latentflow.engine.model_tools.calibration import place_block

            place_block(block, device)  # a large embedding table (Qwen4's n-gram table) stays on the CPU
            budget -= size
            continue
        on_cpu += 1
        block.register_forward_pre_hook(lambda _m, args, kwargs: (_move(args, CPU), _move(kwargs, CPU)), with_kwargs=True)
        block.register_forward_hook(lambda _m, _args, output: _move(output, device))
    return on_cpu


class TransformersFeatures:
    def __init__(self, source: str, precision: str, device: torch.device, layer_indices=None) -> None:
        from transformers import AutoConfig, AutoModel, AutoModelForImageTextToText

        if precision not in ("bf16", "fp16", "fp32", "none", ""):
            raise RuntimeError("Transformers calibration supports bf16, fp16 or fp32; select native for native int8.")
        self.device = device
        if Path(source).is_file() and source.endswith(".safetensors"):  # one quantized file (ComfyUI layout)
            from latentflow.engine.model_tools.quantized_weights import single_file_folder

            source = str(single_file_folder(Path(source)))
        config = AutoConfig.from_pretrained(source, trust_remote_code=False)
        factory = AutoModelForImageTextToText if getattr(config, "vision_config", None) is not None else AutoModel
        self.tokenizer = _fast_tokenizer(source)
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision, torch.float32) if device.type == "cuda" else torch.float32
        from latentflow.engine.model_tools.calibration import from_pretrained

        from latentflow.engine.model_tools.quantized_weights import is_quantized

        packed = device.type == "cuda" and Path(source).is_dir() and is_quantized(Path(source))
        # a quantized model stays packed on the GPU, each layer expanded only while it runs (a 35B MoE: about 21 GB)
        model = from_pretrained(factory, source, dtype, packed_on=device if packed else None)
        keep_layers(model, list(layer_indices or []))
        self.cpu_blocks = 0
        if packed:
            from latentflow.engine.model_tools.calibration import place_block

            place_block(model, device)  # everything but tables over 1 GB, which are looked up on the CPU
        elif device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
            self.cpu_blocks = place(model, device, int(free) - (4 << 30))  # leave room for activations
        else:
            model = model.to(device)
        self.model = model.eval().requires_grad_(False)

    def tokenize(self, text: str, max_length: int):
        encoded = self.tokenizer(text, truncation=True, max_length=max_length, return_offsets_mapping=True)
        if not encoded["input_ids"]:
            raise RuntimeError("The tokenizer produced no tokens for a calibration prompt.")
        return encoded["input_ids"], encoded["offset_mapping"]

    @torch.inference_mode()
    def batch_states(self, batch, indices):
        return [[row.cpu() for row in layer] for layer in self.batch_states_grad(batch, indices)]

    def batch_states_grad(self, batch, indices):
        # Separate forwards avoid relying on a model's padding convention, mask shape or pad token.
        kept = [[] for _ in indices]
        for ids in batch:
            tokens = torch.tensor([ids], device=self.device)
            output = self.model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                output_hidden_states=True, return_dict=True, use_cache=False)
            states = getattr(output, "hidden_states", None)
            if not states:
                raise RuntimeError("This model does not expose text hidden states for calibration.")
            for dest, index in zip(kept, indices):
                if not -len(states) <= index < len(states):
                    raise RuntimeError(f"Layer {index} is outside this model's {len(states)} hidden states.")
                dest.append(merge_streams(states[index], states[-1].shape[-1])[0])
        return kept

    @torch.inference_mode()
    def prefill_states(self, batch, indices, *, batch_prompts=False):
        """Experimental hidden-state extraction that avoids the vocabulary logits head."""
        core = getattr(self.model, "model", None)
        if not isinstance(getattr(core, "language_model", None), torch.nn.Module):
            raise RuntimeError("The donor does not expose a multimodal backbone without the logits head.")
        if not batch:
            return [[] for _ in indices]
        kept = [[] for _ in indices]
        groups = [batch] if batch_prompts else [[ids] for ids in batch]
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id or 0
        for group in groups:
            width = max(map(len, group))
            lengths = torch.tensor([len(ids) for ids in group], device=self.device)
            tokens = torch.tensor([list(ids) + [pad] * (width - len(ids)) for ids in group], device=self.device)
            mask = (torch.arange(width, device=self.device)[None, :] < lengths[:, None]).long()
            result = core(input_ids=tokens, attention_mask=mask, output_hidden_states=True,
                          return_dict=True, use_cache=False)
            states = result.hidden_states
            for dest, index in zip(kept, indices):
                merged = merge_streams(states[index], states[-1].shape[-1])
                dest.extend(merged[row, :len(ids)].cpu() for row, ids in enumerate(group))
        return kept


def load_spatial_vision_features(source: str, device: torch.device, dtype: torch.dtype):
    """Load a Transformers vision tower that emits a rectangular grid of merged image tokens."""
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageTextToText

    from latentflow.models.common.comfy_files import ComfyFile
    from latentflow.models.common.weights import VISION_WEIGHT_PREFIXES, vision_weight_files

    config_source = source
    if Path(source).is_file() and source.endswith(".safetensors"):
        from latentflow.engine.model_tools.quantized_weights import single_file_folder

        config_source = str(single_file_folder(Path(source)))
    config = AutoConfig.from_pretrained(config_source, trust_remote_code=False)
    if getattr(config, "vision_config", None) is None:
        raise RuntimeError(f"{source} has no vision configuration.")
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config, trust_remote_code=False)
    spatial_tower = next((module for name, module in model.named_modules()
                          if name + "." in VISION_WEIGHT_PREFIXES
                          and getattr(getattr(module, "config", None), "spatial_merge_size", None)), None)
    if spatial_tower is None:
        raise RuntimeError(f"{source} has no supported spatial vision tower.")
    tower_class, vision_config = type(spatial_tower), spatial_tower.config
    del spatial_tower, model
    with torch.device("cpu"):
        tower = tower_class(vision_config)
    merge = getattr(tower.config, "spatial_merge_size", None)
    if not isinstance(merge, int) or merge < 1:
        raise RuntimeError(f"{source} does not describe the merged spatial token grid.")
    expected = set(tower.state_dict())
    state = {}
    for path in vision_weight_files(source):
        weights = ComfyFile(path)
        for key in weights.names():
            prefix = next((p for p in VISION_WEIGHT_PREFIXES if key.startswith(p)), "")
            name = key.removeprefix(prefix)
            if name in expected:
                tensor = weights.tensor(key)
                state[name] = tensor.to(dtype=dtype) if tensor.is_floating_point() else tensor
    missing = expected - state.keys()
    if missing:
        raise RuntimeError(f"{source} is missing vision weights: {', '.join(sorted(missing)[:4])}.")
    tower.load_state_dict(state, assign=True)
    tower.to(device=device, dtype=dtype).eval().requires_grad_(False)
    image_processor = AutoImageProcessor.from_pretrained(config_source, trust_remote_code=False)

    def extract(image, max_pixels):
        if image.width * image.height > max_pixels:
            scale = (max_pixels / (image.width * image.height)) ** 0.5
            image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))))
        inputs = image_processor(images=image, return_tensors="pt")
        grid = inputs.get("image_grid_thw")
        pixels = inputs.get("pixel_values")
        if grid is None or pixels is None or tuple(grid.shape) != (1, 3):
            raise RuntimeError(f"{source}'s image processor does not expose a single spatial token grid.")
        frames, rows, cols = (int(value) for value in grid[0])
        if frames != 1 or rows < merge or cols < merge or rows % merge or cols % merge:
            raise RuntimeError(f"{source} returned an unsupported image grid: {frames}×{rows}×{cols}.")
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            output = tower(pixels.to(device=device, dtype=next(tower.parameters()).dtype), grid_thw=grid.to(device))
        tokens = getattr(output, "pooler_output", None)
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.shape[0] != (rows // merge) * (cols // merge):
            raise RuntimeError(f"{source}'s vision tower does not return merged spatial image tokens.")
        return tokens, (rows // merge, cols // merge)

    return tower, extract


def merge_streams(state: torch.Tensor, width: int) -> torch.Tensor:
    """Models with hyper-connections (Qwen4) keep k residual streams side by side in their intermediate hidden states
    (k x the model width) and mix them only after the last layer: the mean of the streams has the last layer's width."""
    if state.shape[-1] != width and state.shape[-1] % width == 0:
        return state.unflatten(-1, (state.shape[-1] // width, width)).mean(-2)
    return state


def load_video_features(source, device, dtype, *, detector=False):
    """Frozen object detector or video encoder for spatial feature extraction."""
    if detector:
        from transformers import AutoModelForZeroShotObjectDetection as Model, AutoProcessor as Processor
    else:
        from transformers import VJEPA2Model as Model, AutoVideoProcessor as Processor
    return Processor.from_pretrained(source), Model.from_pretrained(source, dtype=dtype).to(device).eval().requires_grad_(False)


def load_frozen_vlm(source, device, dtype):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(source, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(source, dtype=dtype, trust_remote_code=False)
    return processor, model.to(device).eval().requires_grad_(False)


def language_processor(source, vision):
    from transformers import AutoProcessor, AutoTokenizer
    processor = AutoProcessor.from_pretrained(source) if vision else None
    return (processor.tokenizer if processor else AutoTokenizer.from_pretrained(source)), processor


def frozen_language_model(source, vision, precision):
    """Read a frozen safetensors backbone. Adapters and objectives live in LatentFlow."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    cls = AutoModelForImageTextToText if vision else AutoModelForCausalLM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    options = dict(dtype=torch.float32 if precision == "FP32" else torch.bfloat16,
                   attn_implementation="eager", use_safetensors=True)
    if precision == "NF4":
        if device != "cuda":
            raise ValueError("NF4 requires CUDA and bitsandbytes")
        from transformers import BitsAndBytesConfig
        options.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                       bnb_4bit_compute_dtype=torch.bfloat16), device_map={"": 0})
    net = cls.from_pretrained(source, **options)
    if precision != "NF4":
        net.to(device)
    if precision == "FP8":
        from latentflow.training.memory.quantize import quantize_linear
        head = net.get_output_embeddings()
        for name, layer in list(net.named_modules()):
            if type(layer) is torch.nn.Linear and layer is not head:
                parent, _, key = name.rpartition(".")
                setattr(net.get_submodule(parent), key, quantize_linear(layer, "fp8_scaled", layer.weight.device))
    return net.requires_grad_(False).eval()
