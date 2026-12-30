"""What a model family must provide to be trainable. The loop knows nothing model specific."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import torch
from PIL import Image, ImageOps

if TYPE_CHECKING:
    from latentflow.models.common.adapters import AdapterSpec
    from latentflow.training.dmd2.settings import Clip, Stream


class TrainingBackend(ABC):
    name: str
    #: width and height of every training image must be a multiple of this
    size_multiple: int = 16
    #: video capable backends override ``encode_frames``
    supports_video: bool = False
    #: edit / control training: ``predict`` and ``sample`` accept reference latents
    supports_references: bool = False
    #: the prompt encoder looks at the reference pictures, so ``encode_prompt`` takes them as a second argument
    prompt_sees_references: bool = False
    frame_multiple: int = 1
    #: the backend loads and encodes a whole training item itself (``encode_item``), e.g. video with sound
    owns_samples: bool = False
    #: settings that do not change what the encoders give, so the Latent & Embed Cache stays valid when they change
    params_without_encoding: frozenset[str] = frozenset()
    #: settings of the Text Encoder node (memory saving); backends that honour them say so
    encoder_params: dict = {}
    saves_encoder_memory: bool = False
    #: settings of a Patch Plan node wired into the model; backends that train coarser tokens say so
    patch_plan: dict = {}
    supports_guide_start: bool = False  # Noise Scheduler "Start From Guide": see ``split_guide``
    supports_patch_plan: bool = False
    #: settings of a Merged Middle node wired into the model (with its Spatial Key under "key")
    merged_middle: dict = {}
    supports_merged_middle: bool = False
    #: block model parallelism across multiple GPUs
    supports_block_parallel: bool = False
    block_devices: tuple[torch.device, ...] = ()

    @staticmethod
    def fit_frames(count: int) -> int:
        """The nearest clip length the model accepts, at or below ``count``."""
        return (max(count, 1) - 1) // 8 * 8 + 1

    def extra_loss(self) -> "torch.Tensor | None":
        """A further loss of the last ``predict`` call (for example on the sound track)."""
        return None

    def capture_inner_states(self, on: bool) -> None:
        """Keep the inner states that ``inner_match_loss`` compares."""

    def inner_match_loss(self) -> "torch.Tensor | None":
        """Distance between an inner state of the trained model and of the frozen one, after both ran."""
        return None

    def fit_spatial_key(self, pairs: Any, ridge: float, linear: bool = True) -> "tuple[float, float | None] | None":
        """Closed-form start of a Spatial Key, for backends that have one."""
        return None

    #: noise levels a distilled model must be trained on; empty: the Noise & Timestep Sampler decides
    sigma_grid: tuple[float, ...] = ()
    #: (lowest, highest) short edge for models that take references at their own shape; None: references follow
    #: the target's bucket and augmentation
    reference_short_edges: tuple[int, int] | None = None
    #: training adapter used when the graph names none; empty: the model needs none
    default_assistant: str = ""
    supports_assistant: bool = True
    assistant: Any = None

    def __init__(self, dit_params: dict[str, Any], device: torch.device) -> None:
        self.params = dit_params
        self.device = device
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            self.dtype = torch.float16
        else:
            self.dtype = torch.bfloat16

    # --- preparation (encoders are dropped before the transformer is loaded) ---
    @abstractmethod
    def load_vae(self) -> None: ...

    @abstractmethod
    def load_text_encoder(self) -> None: ...

    def load_encoders(self) -> None:
        self.load_vae()
        self.load_text_encoder()

    @abstractmethod
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """RGB image to the clean latent the transformer is trained on (CPU tensor, batch of 1)."""

    def encode_frames(self, frames: list[Image.Image]) -> torch.Tensor:
        raise RuntimeError(f"{self.name} trains on images only.")

    def expect_captions(self, captions: list[str]) -> None:
        """The captions that will be encoded, for text encoders that are faster with all of them together."""

    @abstractmethod
    def encode_prompt(self, prompt: str) -> dict[str, torch.Tensor]:
        """Text conditioning for one prompt (CPU tensors)."""

    def prepare_sampling_references(
        self, paths: tuple[Path, ...], size: tuple[int, int],
    ) -> tuple[Callable[[str], dict], list]:
        """Prepare per-sample conditioning and latent references for the standalone sampler.

        Backends with their own media packing can override this method.
        """
        if not paths:
            return self.encode_prompt, []
        if not self.supports_references or self.owns_samples:
            raise RuntimeError(f"Validation Sampler: standalone image references are unavailable for {self.name}.")

        pictures = []
        for path in paths:
            try:
                with Image.open(path) as source:
                    picture = ImageOps.exif_transpose(source).convert("RGB")
                if getattr(self, "reference_short_edges", None):
                    from latentflow.engine.data_pipeline import fit_short_edge

                    picture = fit_short_edge(picture, *self.reference_short_edges, self.size_multiple)
                else:
                    picture = ImageOps.contain(picture, size)
            except OSError as exc:
                raise RuntimeError(f"Validation Sampler: cannot open reference image '{path}'.") from exc
            multiple = self.size_multiple
            aligned = tuple(max(multiple, side // multiple * multiple) for side in picture.size)
            if picture.size != aligned:
                picture = picture.resize(aligned, Image.Resampling.LANCZOS)
            pictures.append(picture)

        def encode(text: str) -> dict:
            return self.encode_prompt(text, pictures) if self.prompt_sees_references else self.encode_prompt(text)

        return encode, [self.encode_image(picture) for picture in pictures]

    @abstractmethod
    def decode_latent(self, latent: torch.Tensor) -> Image.Image: ...

    def decode_pixels(self, latent: torch.Tensor) -> torch.Tensor:
        """Latent to RGB in [-1, 1] keeping gradients; needed by losses that look at the picture."""
        raise RuntimeError(f"{self.name} cannot train with pixel space losses yet.")

    @abstractmethod
    def release_text_encoder(self) -> None: ...

    # --- training ---
    @abstractmethod
    def load_transformer(self, gradient_checkpointing: bool) -> None: ...

    @abstractmethod
    def add_lora(self, rank: int, alpha: float, targets: str, adapter: AdapterSpec, block_filter: str = "") -> list[torch.nn.Parameter]: ...

    @abstractmethod
    def predict(
        self, noisy: torch.Tensor, sigma: torch.Tensor, conditioning: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Velocity prediction (same shape as the latent) at noise level ``sigma`` in [0, 1]."""

    def load_assistant(self, source: str, weight: float = 1.0) -> int:
        """Attach a training only adapter to the loaded transformer; returns the number of layers."""
        if not self.supports_assistant:
            raise RuntimeError(f"{self.name} does not support training adapters.")
        from latentflow.models.common.assistant import Assistant, resolve_adapter

        self.assistant = Assistant(self.transformer, resolve_adapter(source), self.device, weight)
        return self.assistant.layers

    def split_guide(self, references: list, shape: tuple[int, ...]) -> tuple[torch.Tensor, list]:
        """The guide of a clip as a latent of ``shape``, and the references that remain."""
        raise NotImplementedError

    def assistant_off(self):
        """Context in which the model behaves as it will at inference."""
        return self.assistant.off() if self.assistant else nullcontext()

    def rollout_levels(self) -> tuple[float, ...]:
        """Noise levels, ending at 0, that reinforcement learning samples along."""
        if self.sigma_grid:
            return (*self.sigma_grid, 0.0)
        return tuple(float(v) for v in torch.linspace(1.0, 0.0, 13))

    def load_lora(self, path: Path, resize: bool = False) -> tuple[int, int]:
        """Fill the adapters from a saved LoRA. Returns (layers loaded, layers adapted to another rank)."""
        from latentflow.models.common.lora import load_lora, resume_lora

        return resume_lora(self.transformer, path) if resize else (load_lora(self.transformer, path), 0)

    # --- few-step distillation (training/dmd2): the model makes its own clips, from noise ---
    supports_few_step: bool = False

    def few_step_streams(self) -> "tuple[Stream, ...]":
        """What the model generates together, for example the picture and the sound."""
        raise NotImplementedError

    def few_step_clip(self, clip: "Clip") -> "Clip":
        """The nearest clip that the model can generate."""
        return clip

    def few_step_noise(self, clip: "Clip") -> list[torch.Tensor]:
        """Pure noise for every stream."""
        raise NotImplementedError

    def few_step_predict(self, noisy: list[torch.Tensor], times: list[float], conditioning: dict[str, torch.Tensor],
                         clip: "Clip") -> list[torch.Tensor]:
        """Velocity (noise minus clean) of every stream at its own noise level."""
        raise NotImplementedError

    # --- outputs ---
    @abstractmethod
    def sample(
        self, conditioning: dict[str, torch.Tensor], negative: dict[str, torch.Tensor],
        width: int, height: int, steps: int, cfg: float, seed: int,
    ) -> Image.Image: ...

    @abstractmethod
    def save_lora(self, path: Path) -> None: ...
