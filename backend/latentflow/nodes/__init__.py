"""Register all built-in LatentFlow nodes."""

from . import data, ai_loop, encoders, models, architect, world_models, compute, training, losses, metrics, transforms, streams, model_tools, language, control_flow, distillation  # noqa: F401

from .help import apply_help  # noqa: E402

apply_help()
