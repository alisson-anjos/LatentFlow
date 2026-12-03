"""Portable checkpoint descriptions, with an explicit allowlist to keep credentials and dataset paths out."""

import json
from datetime import datetime, timezone

from latentflow import __version__


def checkpoint_metadata(config, step: int, base_model: str, enabled: bool = True) -> dict[str, str]:
    metadata = {"trainer": "LatentFlow", "base_model": base_model}
    if not enabled:
        return metadata
    settings = {name: getattr(config, name) for name in (
        "steps", "learning_rate", "loss_formula", "batch_size", "grad_accum",
        "gradient_checkpointing", "resolution", "video_frames", "save_optimizer_state", "num_gpus", "distributed_strategy",
    )}
    allowed = {
        "lora": ("adapter_type", "rank", "alpha", "factor", "decompose_both", "weight_decompose", "target_modules"),
        "optimizer": ("optimizer_type", "weight_decay", "betas", "eps", "grad_clip"),
        "lr_schedule": ("schedule_type", "warmup_steps", "min_lr_ratio", "num_cycles"),
        "noise": ("schedule_type", "shift", "timestep_sampling"),
    }
    for section, keys in allowed.items():
        source = getattr(config, section)
        settings[section] = {key: source[key] for key in keys if key in source}
    metadata.update({
        "latentflow_metadata_version": "1",
        "latentflow_version": __version__,
        "ss_steps": str(step),
        "ss_max_train_steps": str(config.steps),
        "ss_learning_rate": str(config.learning_rate),
        "ss_network_dim": str(config.lora.get("rank", 16)),
        "ss_network_alpha": str(config.lora.get("alpha", config.lora.get("rank", 16))),
        "latentflow_training_config": json.dumps(settings, sort_keys=True),
        "latentflow_saved_at": datetime.now(timezone.utc).isoformat(),
        "latentflow_resume_note": "Weights and configuration only; matching optimizer state is a separate .pt file.",
    })
    return metadata
