"""Reads the training settings out of a compiled graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from latentflow.core.arch_specs import TEXT_ENCODER_SPECS, VAE_SPECS
from latentflow.core.types import CompiledPlan, GraphNode
from latentflow.engine.guides import PAIRED_MODES
from latentflow.models.common.adapters import KINDS as ADAPTER_KINDS
from latentflow.streams.base import STREAMS
from latentflow.training.memory.plan import unsupported_memory
from latentflow.transforms import OPERATIONS
from latentflow.training.run_chain import output_root, run_output_folder, safe_output_name

#: node types a real training run honours; any other node is refused instead of silently ignored
SUPPORTED_NODES = {
    "dataset_loader", "load_image", "dataset_augment", "dataset_filter", "bucket_planner", "video_frame_extractor",
    "save_to_disk", "data_preview", "reroute", "text_encoder", "vae_encoder", "vae_decoder", "latent_cache",
    "dit_model", "lora_adapter", "custom_loss", "optimizer", "lr_scheduler", "noise_scheduler", "trainer_engine",
    "sample_generator", "gpu_device", "kernel_accelerator", "metrics_monitor", "trigger_alert", "checkpoint_sync",
    "perceptual_loss", "facial_pose_loss", "loss_mixer", "masked_loss", "vlm_critic", "rl_objective",
    "dataset_switch", "noise_schedule_switch", "loss_gate", "training_guard", "validation_evaluator", "prior_preservation",
    "patch_plan", "base_distillation", "merged_middle", "spatial_key",
    "prompt_set", "text_embeddings", "noise_clips", "dmd2_distillation",
}
DATA_NODES = {"dataset_loader", "load_image", "dataset_augment", "dataset_filter", "bucket_planner", "video_frame_extractor", "reroute",
              "vlm_critic", "dataset_switch"}

# every image operation and dataset / caption node is part of the data side
DATA_NODES |= set(OPERATIONS) | set(STREAMS)
SUPPORTED_NODES |= set(OPERATIONS) | set(STREAMS)


def patch_plan_params(plan: CompiledPlan) -> dict[str, Any]:
    """Settings of the Patch Plan wired into the model ({} when there is none)."""
    nodes = plan.nodes_by_id
    found = [nodes[e.source] for e in plan.edges
             if nodes.get(e.source) and nodes[e.source].type == "patch_plan"
             and nodes.get(e.target) and nodes[e.target].type == "dit_model"]
    if len({n.id for n in found}) > 1:
        raise ValueError("Only one Patch Plan can shape the model's tokens.")
    return dict(found[0].params) if found else {}


def merged_middle_params(plan: CompiledPlan) -> dict[str, Any]:
    """Settings of the Merged Middle wired into the model, with its Spatial Key under ``key`` ({} without one)."""
    nodes = plan.nodes_by_id

    def sources(kind: str, target: str) -> dict[str, GraphNode]:
        return {e.source: nodes[e.source] for e in plan.edges if nodes.get(e.source) and nodes[e.source].type == kind
                and nodes.get(e.target) and nodes[e.target].type == target}

    middles = sources("merged_middle", "dit_model")
    if len(middles) > 1:
        raise ValueError("Only one Merged Middle can shape the model's tokens.")
    if not middles:
        return {}
    node_id, node = next(iter(middles.items()))
    keys = {e.source: nodes[e.source] for e in plan.edges if e.target == node_id and nodes.get(e.source)
            and nodes[e.source].type == "spatial_key"}
    if len(keys) > 1:
        raise ValueError("Merged Middle takes one Spatial Key.")
    key_id, key = next(iter(keys.items()), (None, None))
    return {**node.params, "id": node_id, "key": {**key.params, "id": key_id} if key else None}


def unsupported_nodes(nodes: list[GraphNode]) -> list[str]:
    return sorted({n.type for n in nodes} - SUPPORTED_NODES)


def unsupported_settings(nodes: list[GraphNode]) -> list[str]:
    """Options that would change what is learned but that no backend honours yet."""
    found = []
    types = {n.type for n in nodes}
    if types & {"trainer_engine"} and types & {"prompt_set", "text_embeddings", "noise_clips"} and "dmd2_distillation" not in types:
        found.append("a training on prompts and noise alone (connect a DMD2 Distillation node to the Trainer Engine)")
    if any(n.type == "dit_model" and str(n.params.get("architecture", "")).startswith("MAGI-2") for n in nodes) \
            and types & {"dataset_loader", "load_video", "vae_encoder"}:
        found.append("MAGI-2 on video files, as LatentFlow cannot encode video and sound for it (few-step distillation from "
                     "prompts works: template 'MAGI-2 Few-Step Distillation (DMD2)')")
    for node in nodes:
        p = node.params
        anchored = any(n.type == "dit_model" and str(n.params.get("architecture", "")).endswith("FL2VA") for n in nodes)
        if node.type == "dataset_loader" and str(p.get("guide_mode", "none")) not in ("none", *PAIRED_MODES) and not (
                anchored and p.get("guide_mode") == "first_last_video_frames"):
            found.append(f"guide mode '{p.get('guide_mode')}' (use a guide folder mode)")
        if node.type == "dit_model":
            found += unsupported_memory(p)
        if node.type == "dit_model" and (p.get("control_latent_only") or p.get("align_video_refs")) \
                and not str(p.get("architecture", "")).startswith("MiniMax-H3-Video"):
            found.append("control-latent-only / video reference alignment")
        if node.type == "patch_plan" and any(n.type == "dit_model" and not str(n.params.get("architecture", "")).startswith(
                "MiniMax-H3-Video") for n in nodes):
            found.append("Patch Plan on this model (MiniMax-H3 Video only)")
        if node.type == "merged_middle" and any(n.type == "dit_model" and not str(n.params.get("architecture", "")).startswith(
                "MiniMax-H3-Video") for n in nodes):
            found.append("Merged Middle on this model (MiniMax-H3 Video only)")
        if node.type == "perceptual_loss":
            if str(p.get("backbone", "")) == "DreamSim":
                found.append("the DreamSim perceptual backbone (pick DINOv3, DINOv2, SigLIP, LPIPS or FFT)")
            if not p.get("decode_to_rgb", True) and not str(p.get("backbone", "")).startswith("FFT"):
                found.append("perceptual backbones on raw latents (enable 'Decode to RGB')")
        if node.type == "facial_pose_loss" and str(p.get("detector", "mediapipe_facemesh")) != "mediapipe_facemesh":
            found.append(f"the '{p.get('detector')}' alignment detector (pick mediapipe_facemesh)")
        if node.type == "rl_objective" and str(p.get("algorithm", "GRPO")) != "GRPO":
            found.append(f"the {p.get('algorithm')} reinforcement learning algorithm (pick GRPO)")
        if node.type == "lora_adapter":
            if str(p.get("adapter_type", "LoRA")) not in ADAPTER_KINDS:
                found.append(f"adapter type '{p.get('adapter_type')}'")
        if node.type == "trainer_engine":
            strategy = str(p.get("distributed_strategy", "single_gpu"))
            count = int(p.get("num_gpus", 1) or 1)
            if strategy not in ("single_gpu", "pytorch_data_parallel", "pytorch_block_parallel"):
                found.append(f"distributed strategy '{strategy}'")
            if strategy == "single_gpu" and count > 1:
                found.append("multiple GPUs with single_gpu strategy (choose pytorch_data_parallel)")
            if strategy in ("pytorch_data_parallel", "pytorch_block_parallel") and count < 2:
                found.append("multi-GPU training needs at least two GPUs")
    return sorted(set(found + _preset_mismatches(nodes)))


def _preset_mismatches(nodes: list[GraphNode]) -> list[str]:
    """A backend always uses its model's own encoders, so another family's preset must not look honoured."""
    from latentflow.models.plugin_registry import find_model_plugin  # the registry imports the training hooks

    dit = next((n for n in nodes if n.type == "dit_model"), None)
    architecture = str(dit.params.get("architecture", "")) if dit else ""
    # the plugin registry also resolves aliases such as "FLUX.2 Klein (4B Base)"
    plugin = find_model_plugin(architecture) if architecture else None
    if plugin is None:
        return []
    found = []
    for node_types, param, table, label in (
        (("text_encoder",), "encoder_arch", TEXT_ENCODER_SPECS, "text encoder"),
        (("vae_encoder", "vae_decoder"), "vae_type", VAE_SPECS, "VAE"),
    ):
        for node in nodes:
            chosen = table.get(str(node.params.get(param, "")))
            if node.type in node_types and chosen and chosen["family"] != plugin.family and plugin.arch_key not in chosen.get("compatible_with", []):
                found.append(f"{label} preset '{node.params.get(param)}' with a {plugin.family} backbone (pick a {plugin.family} preset)")
    return found


@dataclass
class TrainConfig:
    steps: int
    learning_rate: float
    loss_formula: str
    output_dir: Path
    output_name: str
    save_every: int
    sample_every: int
    batch_size: int
    grad_accum: int
    gradient_checkpointing: bool
    resolution: int
    trigger_word: str
    track_blocks: bool = False
    preview_x0: bool = False
    video_frames: int = 49
    preview_every: int = 0
    save_optimizer_state: bool = True
    save_training_metadata: bool = True
    num_gpus: int = 1
    distributed_strategy: str = "single_gpu"
    grad_checkpoint_mode: str = "full"
    vram_limit_gb: float = 0.0
    resume_from: str = ""
    resume_latest: bool = True
    snr_gamma: float = 0.0
    stop_mode: str = "steps"
    encode_timing: str = "before_training"  # or "first_use": each item encoded when a step first draws it
    epochs: int = 0
    save_every_epochs: int = 0
    lora: dict[str, Any] = field(default_factory=dict)
    optimizer: dict[str, Any] = field(default_factory=dict)
    lr_schedule: dict[str, Any] = field(default_factory=dict)
    noise: dict[str, Any] = field(default_factory=dict)
    sampler: dict[str, Any] = field(default_factory=dict)
    kernel: dict[str, Any] = field(default_factory=dict)
    atlas_trace_every: int = 0
    output_root: Path | None = None  # the Output Directory; output_dir is it, or a run's subfolder of it


#: nodes that only configure the training and therefore must be wired into the graph to count
MUST_BE_WIRED = ("lora_adapter", "lr_scheduler", "noise_scheduler", "sample_generator", "perceptual_loss", "facial_pose_loss",
                 "loss_mixer", "masked_loss", "noise_schedule_switch", "loss_gate", "training_guard", "validation_evaluator", "prior_preservation",
                 "patch_plan", "base_distillation", "merged_middle", "spatial_key", "prompt_set", "text_embeddings", "noise_clips", "dmd2_distillation")


def unwired_nodes(plan: CompiledPlan) -> list[str]:
    """Configuration nodes lying loose on the canvas; they are ignored and reported."""
    linked = {e.source for e in plan.edges} | {e.target for e in plan.edges}
    return [n.type for node_id, n in plan.nodes_by_id.items() if n.type in MUST_BE_WIRED and node_id not in linked]


def _wired_params(plan: CompiledPlan, node_type: str) -> dict[str, Any]:
    linked = {e.source for e in plan.edges} | {e.target for e in plan.edges}
    return dict(next((n.params for node_id, n in plan.nodes_by_id.items() if n.type == node_type and node_id in linked), {}))


def _params(plan: CompiledPlan, node_type: str) -> dict[str, Any]:
    return dict(next((n.params for n in plan.nodes_by_id.values() if n.type == node_type), {}))


def _sample_interval(sampler: dict[str, Any], trainer: dict[str, Any]) -> int:
    value = sampler.get("sample_every_n_steps")
    if value is None:
        value = trainer.get("sample_every", 0)
    return max(0, int(value or 0))


def read_config(plan: CompiledPlan, steps: int, learning_rate: float, loss_formula: str, workspace: Path, run_id: str) -> TrainConfig:
    trainer, loader, dit = _params(plan, "trainer_engine"), _params(plan, "dataset_loader"), _params(plan, "dit_model")
    loader_count = sum(1 for n in plan.nodes_by_id.values() if n.type == "dataset_loader")
    noise_cfg = _wired_params(plan, "noise_scheduler")
    custom_loss_cfg = _wired_params(plan, "custom_loss")
    snr_gamma = max(0.0, float(custom_loss_cfg.get("snr_gamma", 0) or 0))
    if snr_gamma == 0.0:
        snr_gamma = max(0.0, float(noise_cfg.get("snr_gamma", 0) or 0))
    root = output_root(trainer, workspace)
    width, _, height = str(loader.get("resolution", "1024x1024")).partition("x")
    if loader.get("resolution") == "custom":
        width, height = loader.get("custom_width", 1024), loader.get("custom_height", 1024)
    resolution = int((int(width) * int(height or width)) ** 0.5) if str(width).isdigit() else 1024
    return TrainConfig(
        steps=steps, learning_rate=learning_rate, loss_formula=loss_formula,
        output_dir=run_output_folder(trainer, run_id, workspace), output_root=root,
        output_name=safe_output_name(trainer.get("output_name", "")),
        save_every=int(trainer.get("save_every_steps", 0) or 0),
        # the Validation Sampler's own interval decides when it samples; the trainer's is for the x0 preview
        sample_every=_sample_interval(_wired_params(plan, "sample_generator"), trainer),
        preview_every=max(0, int(trainer.get("sample_every", 0) or 0)),
        batch_size=max(1, int(loader.get("batch_size", 1) or 1)),
        grad_accum=max(1, int(trainer.get("grad_accum", 1) or 1)),
        gradient_checkpointing=bool(dit.get("gradient_checkpointing", True)),
        resolution=resolution, trigger_word="" if loader_count > 1 else str(loader.get("trigger_word", "")).strip(),
        atlas_trace_every=max(0, int(trainer.get("atlas_trace_every") or 0)),
        track_blocks=bool(trainer.get("track_block_grads", False)),
        preview_x0=bool(trainer.get("decode_step_preview", False)),
        video_frames=max(1, int(loader.get("num_frames", 49) or 49)),
        save_optimizer_state=bool(trainer.get("save_optimizer_state", True)),
        save_training_metadata=bool(trainer.get("save_training_metadata", True)),
        num_gpus=int(trainer.get("num_gpus", 1) or 1),
        distributed_strategy=str(trainer.get("distributed_strategy", "single_gpu")),
        grad_checkpoint_mode=str(dit.get("grad_checkpoint_mode", "full") or "full"),
        vram_limit_gb=max(0.0, float(trainer.get("vram_limit_gb", 0) or 0)),
        resume_from=str(trainer.get("resume_from_checkpoint", "") or "").strip(),
        resume_latest=bool(trainer.get("resume_latest", True)),
        snr_gamma=snr_gamma,
        stop_mode=str(trainer.get("stop_mode", "steps") or "steps"),
        encode_timing=str(trainer.get("encode_timing", "before_training") or "before_training"),
        epochs=max(1, int(trainer.get("max_epochs", 10) or 10)),
        save_every_epochs=max(0, int(trainer.get("save_every_epochs", 0) or 0)),
        lora=_wired_params(plan, "lora_adapter"), optimizer=_params(plan, "optimizer"),
        lr_schedule=_wired_params(plan, "lr_scheduler"), noise=noise_cfg,
        sampler=_wired_params(plan, "sample_generator"), kernel=_wired_params(plan, "kernel_accelerator"),
    )
