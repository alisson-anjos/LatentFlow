"""Parse validation samples for graph checks, training and inference."""

import inspect
from typing import Any


def parse_sample_resolution(params: dict[str, Any]) -> tuple[int, int]:
    """Return ``(width, height)`` for a Validation Sampler, tolerating labels like ``832x480 (Video)``."""
    size = str(params.get("sample_resolution", "1024x1024")).strip()
    if size == "custom":
        return int(params.get("custom_width", 1024)), int(params.get("custom_height", 1024))
    w, h = size.split()[0].split("x")
    return int(w), int(h)


def sample_frames_kwargs(backend: Any, params: dict[str, Any]) -> dict[str, int]:
    """Return ``{"frames": n}`` only when configured and accepted by a video backend."""
    frames = int(params.get("sample_frames") or 0)
    if frames <= 0 or not getattr(backend, "supports_video", False):
        return {}
    if "frames" not in inspect.signature(backend.sample).parameters:
        return {}
    return {"frames": frames}


def sampling_requests(params: dict[str, Any]) -> list[tuple[str, list[str]]]:
    samples = params.get("validation_samples")
    if isinstance(samples, list) and samples:
        return [(str(sample["prompt"]).strip(), sample.get("refs") or []) for sample in samples
                if isinstance(sample, dict) and str(sample.get("prompt") or "").strip()]
    rows = str(params.get("control_input_paths") or "").splitlines()
    return [(prompt.strip(), [path.strip() for path in rows[index].split("|") if path.strip()] if index < len(rows) else [])
            for index, prompt in enumerate(str(params.get("test_prompts", "")).splitlines()) if prompt.strip()]
