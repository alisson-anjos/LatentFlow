"""Parse validation samples for graph checks, training and inference."""

from typing import Any


def sampling_requests(params: dict[str, Any]) -> list[tuple[str, list[str]]]:
    samples = params.get("validation_samples")
    if isinstance(samples, list) and samples:
        return [(str(sample["prompt"]).strip(), sample.get("refs") or []) for sample in samples
                if isinstance(sample, dict) and str(sample.get("prompt") or "").strip()]
    rows = str(params.get("control_input_paths") or "").splitlines()
    return [(prompt.strip(), [path.strip() for path in rows[index].split("|") if path.strip()] if index < len(rows) else [])
            for index, prompt in enumerate(str(params.get("test_prompts", "")).splitlines()) if prompt.strip()]
