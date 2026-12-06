"""One interface over the two ways of running a vision language model."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from latentflow.core.types import GraphNode
from latentflow.engine.media import media_kind

NATIVE = "local_native"
DYNAMIC_VRAM_MODES = ("off", "auto", "full")
#: leave at least 2 GiB free on the GPU when DynamicVRAM auto-sizes or runs alongside training
_MIN_FREE_VRAM_BYTES = 2 * 1024**3
#: video frames are shown smaller than stills so that a clip stays affordable
_VIDEO_PIXELS = 384 * 384
_IMAGE_PIXELS = 1280 * 32 * 32


def _module_bytes(module: Any) -> int:
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        total += tensor.numel() * tensor.element_size()
    return total


def compute_offload_layers(model: Any, mode: str, free_bytes: int, min_free_bytes: int = _MIN_FREE_VRAM_BYTES) -> int:
    """Return how many decoder layers of a Qwen3-VL model should be offloaded via DynamicVRAM."""
    layers = list(getattr(getattr(model, "language_model", None), "layers", ()))
    if not layers or mode == "off":
        return 0
    if mode == "full":
        return len(layers)
    total_bytes = _module_bytes(model)
    budget = free_bytes - min_free_bytes
    if total_bytes <= budget:
        return 0
    # Keep fixed components (embed_tokens, norm, visual) + as many leading layers as fit in budget
    layer_bytes = [_module_bytes(layer) for layer in layers]
    fixed_bytes = max(0, total_bytes - sum(layer_bytes))
    remaining = budget - fixed_bytes
    kept = 0
    for size in layer_bytes:
        if remaining >= size:
            remaining -= size
            kept += 1
        else:
            break
    return len(layers) - kept


class _SwappedDecoderLayer:
    """Thin nn.Module wrapper delegating a Qwen3-VL DecoderLayer through BlockSwapper."""

    @staticmethod
    def wrap(layer: Any, swapper: Any) -> Any:
        from torch import nn

        class SwappedLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer = layer
                self.swapper = swapper

            def forward(self, *args: Any, **kwargs: Any) -> Any:
                if args and hasattr(args[0], "device") and args[0].device.type == "cpu" and self.swapper.device.type != "cpu":
                    return self.layer(*args, **kwargs)
                return self.swapper.run(self.layer, *args)

        return SwappedLayer()


class _StreamedVisual:
    """Wraps Qwen3-VL VisionTower so its weights stream to GPU only while encoding images."""

    @staticmethod
    def wrap(visual: Any, device: Any) -> Any:
        from torch import nn

        from latentflow.training.memory.block_swap import stream_module

        class StreamedVisualModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.visual = visual
                self.target_device = device

            def forward(self, *args: Any, **kwargs: Any) -> Any:
                if args and hasattr(args[0], "device") and args[0].device.type == "cpu":
                    return self.visual(*args, **kwargs)
                with stream_module(self.visual, self.target_device):
                    return self.visual(*args, **kwargs)

        return StreamedVisualModule()


def attach_dynamic_vram(model: Any, device: Any, offload_layers: int, stream_visual: bool = False) -> Any:
    """Keep leading layers on ``device`` and stream the trailing ``offload_layers`` via BlockSwapper."""
    from latentflow.training.memory.block_swap import BlockSwapper

    layers = model.language_model.layers
    offload_layers = max(0, min(int(offload_layers), len(layers)))
    if offload_layers == 0 and not stream_visual:
        model.to(device)
        return None
    model.requires_grad_(False)
    # Keep small shared pieces on the compute device; offload the heavy decoder blocks + optional visual tower
    model.language_model.embed_tokens.to(device)
    model.language_model.norm.to(device)
    if stream_visual:
        model.visual.to("cpu")
        model.visual = _StreamedVisual.wrap(model.visual, device)
    else:
        model.visual.to(device)
    split = len(layers) - offload_layers
    for i in range(split):
        layers[i].to(device)
    if offload_layers == 0:
        return None
    offloaded = [layers[i] for i in range(split, len(layers))]
    swapper = BlockSwapper(offloaded, device, pinned=device.type == "cuda")
    for idx, i in enumerate(range(split, len(layers))):
        layers[i] = _SwappedDecoderLayer.wrap(offloaded[idx], swapper)
    return swapper


@dataclass
class VlmAnswer:
    text: str
    preview: str | None = None
    error: str = ""


class RemoteSession:
    """Ollama, LM Studio, vLLM or a hosted API, through ``engine.vlm_captioner``."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params

    def ask(self, path: Path, instruction: str, prefix: str) -> VlmAnswer:
        from latentflow.engine.vlm_captioner import caption_media_with_vlm

        text, preview, error = caption_media_with_vlm(path, {**self.params, "rubric": instruction, "trigger_prefix": prefix})
        return VlmAnswer(text, preview, error or "")

    def close(self) -> None:
        pass


def _model_source(params: dict[str, Any], default: str) -> str:
    source = str(params.get("model_name", "") or "").strip() or default
    if source.startswith("./workspace/"):
        return str(Path(__file__).resolve().parents[3] / source)
    return source


class NativeSession:
    """Qwen3-VL inside this process, in plain PyTorch, with optional DynamicVRAM streaming."""

    def __init__(self, params: dict[str, Any]) -> None:
        import torch

        from latentflow.models.qwen3_vl.weights import DEFAULT_REPO, load_qwen3_vl

        source = _model_source(params, DEFAULT_REPO)
        if "qwen3-vl" not in source.lower() and not Path(source).expanduser().is_dir():
            raise RuntimeError(f"Provider '{NATIVE}' runs Qwen3-VL checkpoints; set Model ID to for example '{DEFAULT_REPO}' "
                               f"(got '{source}').")
        self.frames = max(1, int(params.get("video_frames_to_sample", 4) or 4))
        self.dynamic_vram = str(params.get("dynamic_vram", "auto") or "auto").strip().lower()
        if self.dynamic_vram not in DYNAMIC_VRAM_MODES:
            self.dynamic_vram = "auto"
        self.swapper: Any = None
        self.offloaded_layers: int = 0
        self._precision = str(params.get("model_precision", "bf16"))
        cuda = torch.cuda.is_available()
        device = torch.device("cuda" if cuda else "cpu")
        if cuda and self._precision == "int8":
            # built in system memory and compressed layer by layer, so the GPU never holds the full precision model
            model = load_qwen3_vl(source, torch.device("cpu"), torch.bfloat16)
            _to_int8(model, torch.device("cpu") if self.dynamic_vram != "off" else device)
        elif cuda and self.dynamic_vram != "off":
            model = load_qwen3_vl(source, torch.device("cpu"), torch.bfloat16)
        else:
            model = load_qwen3_vl(source, device, torch.bfloat16 if cuda else torch.float32)

        if cuda and self.dynamic_vram != "off":
            free_bytes, _ = torch.cuda.mem_get_info(device)
            offload = compute_offload_layers(model, self.dynamic_vram, free_bytes)
            self.offloaded_layers = offload
            self.swapper = attach_dynamic_vram(model, device, offload, stream_visual=(self.dynamic_vram == "full"))
        elif cuda and self._precision == "int8":
            model.to(device)
        self.model = model

    def generate_safe(self, images: list[Any], text: str, system: str = "", max_new_tokens: int = 384,
                      max_pixels: int = _IMAGE_PIXELS, training_active: bool = False) -> str:
        """Run generation with automatic CPU fallback when GPU headroom is tight during training."""
        import torch

        if training_active and torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes < _MIN_FREE_VRAM_BYTES:
                return self._generate_on_cpu(images, text, system, max_new_tokens, max_pixels)
        try:
            return self.model.generate(images, text, system, max_new_tokens=max_new_tokens, max_pixels=max_pixels)
        except torch.cuda.OutOfMemoryError:
            if not training_active and self.dynamic_vram == "off":
                raise
            torch.cuda.empty_cache()
            return self._generate_on_cpu(images, text, system, max_new_tokens, max_pixels)

    def _generate_on_cpu(self, images: list[Any], text: str, system: str, max_new_tokens: int, max_pixels: int) -> str:
        import torch

        prev_device = self.model.device
        # Move lightweight GPU pieces to CPU for a safe, OOM-free fallback reply, then restore
        self.model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            return self.model.generate(images, text, system, max_new_tokens=max_new_tokens, max_pixels=max_pixels)
        finally:
            if prev_device.type == "cuda" and self.offloaded_layers == 0:
                self.model.to(prev_device)
            elif prev_device.type == "cuda":
                self.model.language_model.embed_tokens.to(prev_device)
                self.model.language_model.norm.to(prev_device)
                layers = self.model.language_model.layers
                split = max(0, len(layers) - self.offloaded_layers)
                for i in range(split):
                    layers[i].to(prev_device)

    def ask(self, path: Path, instruction: str, prefix: str) -> VlmAnswer:
        from latentflow.vlm.frames import pictures_of
        from latentflow.execution.core import image_data_url

        try:
            pictures = pictures_of(path, self.frames)
        except Exception as exc:
            return VlmAnswer("", None, str(exc))
        video = media_kind(path) == "video"
        question = (f"{instruction}\n\n(The pictures are {len(pictures)} frames of one video in order; describe it as a "
                    f"video, including motion.)" if video and len(pictures) > 1 else instruction)
        text = self.generate_safe(pictures, question, max_new_tokens=320, max_pixels=_VIDEO_PIXELS if video else _IMAGE_PIXELS)
        if prefix and not text.lower().startswith(prefix.lower()):
            text = f"{prefix}, {text}"
        return VlmAnswer(text, image_data_url(pictures[0], 320), "" if text else "the model returned nothing")

    def close(self) -> None:
        import torch

        if self.swapper is not None:
            self.swapper.clear_prefetch()
            self.swapper = None
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class TransformersSession(NativeSession):
    """The same media interface with an optional inference library."""

    def __init__(self, params: dict[str, Any]) -> None:
        from latentflow.vlm.transformers_backend import TransformersModel

        if params.get("model_precision", "bf16") != "bf16":
            raise RuntimeError("The transformers backend currently supports bf16 weights; choose bf16 or native int8.")
        self.frames = max(1, int(params.get("video_frames_to_sample", 4) or 4))
        self.model = TransformersModel(
            _model_source(params, "Qwen/Qwen3.5-9B"),
            dynamic_vram=str(params.get("dynamic_vram", "auto") or "auto"),
        )

    def close(self) -> None:
        if self.model is not None:
            self.model.close()
            self.model = None


def _to_int8(model, device) -> None:
    from torch import nn

    from latentflow.training.memory.quantize import quantize_linear

    for owner in list(model.modules()):
        for name, child in list(owner.named_children()):
            if type(child) is nn.Linear:
                setattr(owner, name, quantize_linear(child, "int8convrot", device))
    model.to(device)


def open_session(node: GraphNode) -> NativeSession | RemoteSession:
    params = dict(node.params)
    if str(params.get("provider", NATIVE)) == "local_transformers":
        return TransformersSession(params)
    return NativeSession(params) if str(params.get("provider", NATIVE)) == NATIVE else RemoteSession(params)
