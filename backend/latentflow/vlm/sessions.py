"""One interface over the two ways of running a vision language model."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from latentflow.core.types import GraphNode
from latentflow.engine.media import media_kind

NATIVE = "local_native"
#: video frames are shown smaller than stills so that a clip stays affordable
_VIDEO_PIXELS = 384 * 384
_IMAGE_PIXELS = 1280 * 32 * 32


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
    """Qwen3-VL inside this process, in plain PyTorch."""

    def __init__(self, params: dict[str, Any]) -> None:
        import torch

        from latentflow.models.qwen3_vl.weights import DEFAULT_REPO, load_qwen3_vl

        source = _model_source(params, DEFAULT_REPO)
        if "qwen3-vl" not in source.lower() and not Path(source).expanduser().is_dir():
            raise RuntimeError(f"Provider '{NATIVE}' runs Qwen3-VL checkpoints; set Model ID to for example '{DEFAULT_REPO}' "
                               f"(got '{source}').")
        self.frames = max(1, int(params.get("video_frames_to_sample", 4) or 4))
        cuda = torch.cuda.is_available()
        if cuda and str(params.get("model_precision", "bf16")) == "int8":
            # built in system memory and compressed layer by layer, so the GPU never holds the full precision model
            model = load_qwen3_vl(source, torch.device("cpu"), torch.bfloat16)
            _to_int8(model, torch.device("cuda"))
            self.model = model
        else:
            self.model = load_qwen3_vl(source, torch.device("cuda" if cuda else "cpu"), torch.bfloat16 if cuda else torch.float32)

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
        text = self.model.generate(pictures, question, max_new_tokens=320, max_pixels=_VIDEO_PIXELS if video else _IMAGE_PIXELS)
        if prefix and not text.lower().startswith(prefix.lower()):
            text = f"{prefix}, {text}"
        return VlmAnswer(text, image_data_url(pictures[0], 320), "" if text else "the model returned nothing")

    def close(self) -> None:
        import torch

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
        self.model = TransformersModel(_model_source(params, "Qwen/Qwen3.5-0.8B"))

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
