"""Execution handlers for Model Architect nodes (modular build, clone, compile, train from scratch, export)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from latentflow.architect import (
    ArchitectureBlueprint,
    BlockStackSpec,
    CompiledArchitecture,
    InputStemSpec,
    OutputHeadSpec,
    clone_preset_blueprint,
    export_standalone_model,
    infer_blueprint_from_safetensors,
    inspect_blueprint,
    train_from_scratch,
)
from latentflow.architect.trainer import render_sample_preview
from latentflow.core.types import GraphNode
from latentflow.execution.core import ExecutionContext, NodeResult, executor, image_data_url, in_thread
from latentflow.execution.gallery import gallery_entry


def _resolve_output_path(ctx: ExecutionContext, raw: str) -> Path:
    """Resolve an output path relative to the project root (ctx.workspace.parent), matching training/config.py."""
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = ctx.workspace.parent / p
    return p


def _parse_validation_samples(params: dict[str, Any], ctx: ExecutionContext) -> list[dict[str, Any]]:
    """Parse validation_samples (or test_prompts + control_input_paths) identically to Validation Sampler."""
    size_mode = str(params.get("output_size_mode") or "match_ref_1")
    custom_w = int(params.get("sample_width") or 1024)
    custom_h = int(params.get("sample_height") or 1024)
    out: list[dict[str, Any]] = []
    raw_list = params.get("validation_samples")
    if isinstance(raw_list, list) and raw_list:
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            refs = [str(ctx.resolve_path(str(r).strip())) for r in (item.get("refs") or []) if str(r).strip()]
            prompt = str(item.get("prompt") or "").strip()
            if refs or prompt:
                out.append({"prompt": prompt, "refs": refs, "size_mode": size_mode, "custom_width": custom_w, "custom_height": custom_h})
        return out

    p_lines = [x.strip() for x in str(params.get("test_prompts") or "").splitlines() if x.strip()]
    r_lines = [x.strip() for x in str(params.get("control_input_paths") or "").splitlines() if x.strip()]
    count = max(len(p_lines), len(r_lines))
    for i in range(count):
        prompt = p_lines[i] if i < len(p_lines) else ""
        refs = [str(ctx.resolve_path(x.strip())) for x in (r_lines[i].split("|") if i < len(r_lines) else []) if x.strip()]
        if refs or prompt:
            out.append({"prompt": prompt, "refs": refs, "size_mode": size_mode, "custom_width": custom_w, "custom_height": custom_h})
    return out


def _detect_vae_path(ctx: ExecutionContext) -> str | None:
    for n in ctx.plan.nodes_by_id.values():
        if n.type == "vae_encoder":
            vp = str(n.params.get("vae_repo_or_path") or "").strip()
            if vp and Path(vp).is_file():
                return vp
    return None


def _require_arch(inputs: dict[str, Any], who: str) -> ArchitectureBlueprint:
    bp = inputs.get("arch")
    if not isinstance(bp, ArchitectureBlueprint):
        raise RuntimeError(f"{who}: connect an Architecture input (from Clone Existing Architecture or Architecture Input Stem).")
    return bp.model_copy(deep=True)


def _require_compiled(inputs: dict[str, Any], who: str) -> CompiledArchitecture:
    from latentflow.architect.world_model import WorldModelArchitecture

    if isinstance(inputs.get("model"), WorldModelArchitecture):
        return inputs["model"]
    m = inputs.get("model")
    if not isinstance(m, CompiledArchitecture):
        raise RuntimeError(f"{who}: connect a Compiled Model (from Compile & Inspect Model).")
    return m


@executor("arch_clone")
async def arch_clone(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    mode = str(node.params.get("source_mode") or "built_in_preset")
    scale = str(node.params.get("scale") or "micro (~25M)")
    if mode == "safetensors_file":
        raw = str(node.params.get("safetensors_path") or "").strip()
        path = ctx.resolve_path(raw) if raw else None
        if path is None or not path.is_file():
            raise RuntimeError(f"Clone Existing Architecture: safetensors file not found ('{raw}').")
        bp = await in_thread(infer_blueprint_from_safetensors, path, scale)
    else:
        preset = str(node.params.get("preset") or "")
        bp = clone_preset_blueprint(preset, scale=scale)

    custom_name = str(node.params.get("name") or "").strip()
    if custom_name:
        bp.name = custom_name
    info = inspect_blueprint(bp)
    return NodeResult(
        values={"arch": bp},
        label=bp.name,
        value=f"{info['total_params_m']}M params · {info['total_layers']}L",
        details=info,
    )


@executor("arch_input_stem")
async def arch_input_stem(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    p = node.params
    modality = str(p.get("modality") or "image_dit")
    stem = InputStemSpec(
        stem_type=str(p.get("stem_type") or "patch_embed_2d"),
        in_channels=int(p.get("in_channels") or 16),
        guide_channels=int(p.get("guide_channels") or 0),
        patch_size=int(p.get("patch_size") or 2),
        temporal_patch_size=int(p.get("temporal_patch_size") or 1),
        audio_channels=int(p.get("audio_channels") or 16),
        audio_patch_size=int(p.get("audio_patch_size") or 2),
        sample_audio_len=int(p.get("sample_audio_len") or 64),
        vocab_size=int(p.get("vocab_size") or 32768),
        hidden_size=int(p.get("hidden_size") or 512),
        cond_dim=int(p.get("cond_dim") or 0),
        pos_encoding=str(p.get("pos_encoding") or "rope_2d"),
        sample_height=int(p.get("sample_height") or 32),
        sample_width=int(p.get("sample_width") or 32),
        sample_frames=int(p.get("sample_frames") or 1),
        sensors=str(p.get("sensors") or "obs:64"),
        sensor_patch=int(p.get("sensor_patch") or 128),
        action_dim=int(p.get("action_dim") if p.get("action_dim") is not None else 2),
        context_len=int(p.get("context_len") or 32),
        latent_dim=int(p.get("latent_dim") or 192),
        plastic_memory=bool(p.get("plastic_memory", False)),
        memory_units=int(p.get("memory_units") or 2048),
        reflex_path=bool(p.get("reflex_path", True)),
        frozen=bool(p.get("frozen", False)),
    )
    if modality == "world_model" and stem.stem_type != "sensor_embed":
        stem.stem_type = "sensor_embed"
    default_head = {
        "image_dit": OutputHeadSpec(head_type="unpatchify_2d", out_channels=stem.in_channels, patch_size=stem.patch_size, objective="flow_matching"),
        "video_dit": OutputHeadSpec(head_type="unpatchify_3d", out_channels=stem.in_channels, patch_size=stem.patch_size, temporal_patch_size=stem.temporal_patch_size, objective="flow_matching"),
        "omni_av_dit": OutputHeadSpec(head_type="unpatchify_3d", out_channels=stem.in_channels, audio_channels=stem.audio_channels, patch_size=stem.patch_size, temporal_patch_size=stem.temporal_patch_size, audio_patch_size=stem.audio_patch_size, objective="flow_matching"),
        "audio_dit": OutputHeadSpec(head_type="unpatchify_1d", out_channels=stem.in_channels, audio_patch_size=stem.audio_patch_size, objective="flow_matching"),
        "llm": OutputHeadSpec(head_type="lm_head", vocab_size=stem.vocab_size, objective="next_token_ce"),
        "unet": OutputHeadSpec(head_type="conv_out_2d", out_channels=stem.in_channels, objective="epsilon"),
        "vae": OutputHeadSpec(head_type="conv_out_2d", out_channels=stem.in_channels, objective="reconstruction_l1_mse"),
        "world_model": OutputHeadSpec(head_type="latent_predictor", objective="jepa_sigreg"),
    }.get(modality, OutputHeadSpec())

    bp = ArchitectureBlueprint(
        name=str(p.get("name") or "MyScratchModel"),
        source_preset="from_scratch",
        modality=modality,
        stem=stem,
        stacks=[],
        head=default_head,
    )
    info = inspect_blueprint(bp)
    return NodeResult(
        values={"arch": bp},
        label=bp.name,
        value=f"{stem.stem_type} · d={stem.hidden_size}",
        details=info,
    )


@executor("arch_block_stack")
async def arch_block_stack(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    bp = _require_arch(inputs, "Architecture Block Stack")
    p = node.params
    inherited_h = bp.stacks[-1].hidden_size if bp.stacks else bp.stem.hidden_size
    hidden = int(p.get("hidden_size") or 0) or inherited_h

    stack = BlockStackSpec(
        name=str(p.get("stack_name") or "main_blocks"),
        block_type=str(p.get("block_type") or "dit_block"),
        num_layers=int(p.get("num_layers") or 8),
        hidden_size=hidden,
        num_heads=int(p.get("num_heads") or 8),
        num_kv_heads=int(p.get("num_kv_heads") or 8),
        attention_type=str(p.get("attention_type") or "mha"),
        ffn_type=str(p.get("ffn_type") or "swiglu"),
        mlp_ratio=float(p.get("mlp_ratio") or 4.0),
        num_experts=int(p.get("num_experts") or 8),
        top_k=int(p.get("top_k") or 2),
        shared_expert=bool(p.get("shared_expert", True)),
        norm_type=str(p.get("norm_type") or "rmsnorm"),
        qk_norm=bool(p.get("qk_norm", True)),
        modulation=str(p.get("modulation") or "adaln_zero"),
        hybrid_full_every=int(p.get("hybrid_full_every") or 4),
        frozen=bool(p.get("frozen", False)),
        zero_init_residual=bool(p.get("zero_init_residual", False)),
    )
    if str(p.get("stack_mode") or "append") == "replace_all":
        bp.stacks = [stack]
    else:
        bp.stacks.append(stack)

    info = inspect_blueprint(bp)
    return NodeResult(
        values={"arch": bp},
        label=f"{stack.num_layers}× {stack.block_type}",
        value=f"{info['total_params_m']}M params · {info['total_layers']}L total",
        details=info,
    )


@executor("arch_output_head")
async def arch_output_head(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    bp = _require_arch(inputs, "Architecture Output Head")
    p = node.params
    bp.head = OutputHeadSpec(
        head_type=str(p.get("head_type") or bp.head.head_type),
        out_channels=int(p.get("out_channels") or bp.head.out_channels),
        audio_channels=int(p.get("audio_channels") or bp.head.audio_channels),
        patch_size=int(p.get("patch_size") or bp.head.patch_size),
        temporal_patch_size=int(p.get("temporal_patch_size") or bp.head.temporal_patch_size),
        audio_patch_size=int(p.get("audio_patch_size") or bp.head.audio_patch_size),
        vocab_size=int(p.get("vocab_size") or bp.head.vocab_size),
        objective=str(p.get("objective") or bp.head.objective),
        pred_horizon=int(p.get("pred_horizon") or bp.head.pred_horizon),
        policy_head=bool(p.get("policy_head", bp.head.policy_head)),
        extra_heads=str(p.get("extra_heads") if p.get("extra_heads") is not None else bp.head.extra_heads),
        frozen=bool(p.get("frozen", False)),
    )
    if bp.modality == "world_model" and (bp.head.head_type != "latent_predictor" or bp.head.objective != "jepa_sigreg"):
        raise RuntimeError("Architecture Output Head: a world model needs the 'latent_predictor' head and the 'jepa_sigreg' objective.")
    info = inspect_blueprint(bp)
    return NodeResult(
        values={"arch": bp},
        label=bp.head.head_type,
        value=f"{bp.head.objective} · {info['total_params_m']}M params",
        details=info,
    )


@executor("arch_compile")
async def arch_compile(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    bp = _require_arch(inputs, "Compile & Inspect Model")
    if not bp.stacks:
        raise RuntimeError("Compile & Inspect Model: add at least one Architecture Block Stack before compiling.")

    if bp.modality == "world_model":
        from latentflow.architect.world_model import WorldModelArchitecture
        model = await in_thread(WorldModelArchitecture, bp)
    else:
        model = await in_thread(CompiledArchitecture, bp)
    warm_raw = str(node.params.get("warm_start_path") or "").strip()
    warm_info = None
    if warm_raw:
        wpath = ctx.resolve_path(warm_raw)
        if wpath is None or not wpath.is_file():
            raise RuntimeError(f"Compile & Inspect Model: warm-start file not found ('{warm_raw}').")
        warm_info = await in_thread(model.warm_start_from_safetensors, wpath)

    info = inspect_blueprint(bp)
    exact = model.exact_param_counts()
    details = {**info, **exact}
    if warm_info:
        details["warm_start"] = warm_info
    return NodeResult(
        values={"model": model, "arch": bp},
        label=f"{bp.name} ({exact['total_params_m']}M)",
        value=f"Est. Train VRAM: ~{info['est_vram_train_gb']} GB",
        details=details,
    )


@executor("arch_train_scratch")
async def arch_train_scratch(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    model = _require_compiled(inputs, "Train Model From Scratch")
    from latentflow.architect.world_model import WorldModelArchitecture
    if isinstance(model, WorldModelArchitecture):
        from .world_models import train_world_model_node
        return await train_world_model_node(node, inputs, ctx, model)
    dataset_items = inputs.get("dataset")
    if dataset_items is not None and not isinstance(dataset_items, list):
        dataset_items = list(dataset_items) if hasattr(dataset_items, "__iter__") else None
    latents = inputs.get("latent")
    if latents is not None and not isinstance(latents, list):
        latents = [latents]
    conditioning = inputs.get("conditioning")
    if conditioning is not None and not isinstance(conditioning, list):
        conditioning = [conditioning]
    guides = inputs.get("guide")
    if guides is not None and not isinstance(guides, list):
        guides = [guides]

    p = node.params
    steps = int(p.get("steps") or 50)
    batch_size = int(p.get("batch_size") or 2)
    lr = float(p.get("lr") or 3e-4)
    wd = float(p.get("weight_decay") or 0.01)
    optimizer_type = str(p.get("optimizer_type") or "AdamW")
    distributed_strategy = str(p.get("distributed_strategy") or "single")
    num_gpus = int(p.get("num_gpus") or 1)
    precision = str(p.get("precision") or "bf16")
    grad_ckpt = bool(p.get("grad_checkpointing", True))
    ema_decay = float(p.get("ema_decay", 0.995))
    cond_dropout = float(p.get("cond_dropout", 0.10))
    cfg_scale = float(p.get("cfg_scale", 3.5))
    log_every = max(1, int(p.get("log_every") or 10))
    sample_every = int(p.get("sample_every") or 0)
    sample_steps = int(p.get("sample_steps") or 20)
    save_every = int(p.get("save_every") or 0)
    keep_last_checkpoints = int(p.get("keep_last_checkpoints", 3))
    save_optimizer_state = bool(p.get("save_optimizer_state", False))
    resume_raw = str(p.get("resume_from") or "").strip()
    resume_path = ctx.resolve_path(resume_raw) if resume_raw else None
    out_raw = str(p.get("output_dir") or f"./workspace/models/{model.blueprint.name}")
    out_dir = _resolve_output_path(ctx, out_raw)

    # Auto-detect connected VAE Encoder, arch_sample, and vae_decoder nodes so live pulses animate the exact active node!
    decode_vae_path = _detect_vae_path(ctx)
    sample_node_id: str | None = None
    vae_dec_node_id: str | None = None
    custom_val_samples: list[dict[str, Any]] = []
    for n in ctx.plan.nodes_by_id.values():
        if n.type == "arch_sample":
            sample_node_id = sample_node_id or n.id
            parsed = _parse_validation_samples(n.params, ctx)
            if any(s.get("refs") for s in parsed):
                custom_val_samples = parsed
        elif n.type == "vae_decoder":
            vae_dec_node_id = vae_dec_node_id or n.id

    import time as _time
    from latentflow.training.telemetry import gpu_state

    loop = asyncio.get_running_loop()
    state = {"last_emit": 0.0, "last_loss": 0.0, "last_gpu": {}, "last_gpu_ts": 0.0}
    bp = model.blueprint
    obj_name = getattr(bp.head, "objective", "flow_matching")
    loss_label = "Flow Matching Loss" if obj_name == "flow_matching" else str(obj_name)

    def _on_metrics(info: dict[str, Any]) -> None:
        step = int(info["step"])
        total = int(info["max_steps"])
        loss_val = float(info["loss"])
        grad_norm = float(info["grad_norm"])
        cur_lr = float(info["lr"])
        state["last_loss"] = loss_val

        now = _time.perf_counter()
        # Emit full TelemetryDock step_metrics (loss, grad_norm, LR, PSNR, VRAM, GPU, block_grads, node card)
        # Throttled to <= 4 Hz on fast micro-steps so 50k-step runs stay silky smooth, always emitting step 1, log_every & final step
        should_emit = (step == 1 or step == total or step % log_every == 0 or (now - state["last_emit"]) >= 0.25)
        if should_emit:
            state["last_emit"] = now
            if (now - state["last_gpu_ts"]) >= 1.5 or not state["last_gpu"]:
                try:
                    state["last_gpu"] = gpu_state()
                except Exception:
                    state["last_gpu"] = {}
                state["last_gpu_ts"] = now
            ev = {
                "type": "step_metrics",
                **info,
                **state["last_gpu"],
                "backend_engine": f"{bp.name} ({info.get('optimizer', optimizer_type)})",
                "loss_breakdown": {
                    "total": {
                        "label": loss_label,
                        "color": "#2dd4bf",
                        "raw": loss_val,
                        "weight": 1.0,
                        "weighted": loss_val,
                    }
                },
                "per_node": {
                    node.id: {
                        "primary_label": f"Step {step}/{total}",
                        "primary_value": f"loss {loss_val:.4f} | grad {grad_norm:.2f}",
                        "chart_value": loss_val,
                    }
                },
            }
            loop.call_soon_threadsafe(asyncio.create_task, ctx.emit(ev))

        if step == 1 or step % log_every == 0 or step == total:
            loop.call_soon_threadsafe(
                asyncio.create_task,
                ctx.log("info", f"[Model Architect] step {step}/{total} | loss={loss_val:.4f} | grad={grad_norm:.3f} | lr={cur_lr:.2e} | {info.get('step_ms', 0):.0f}ms"),
            )

    def _ref_data_urls(paths: list[str] | None) -> list[str]:
        from PIL import Image
        urls: list[str] = []
        for rp in paths or []:
            if not rp:
                continue
            p_ref = Path(rp)
            if p_ref.is_file():
                try:
                    with Image.open(p_ref) as rim:
                        urls.append(image_data_url(rim.convert("RGB"), 384))
                        continue
                except Exception:
                    pass
            from urllib.parse import quote
            urls.append(f"/api/dataset/image?path={quote(str(rp), safe='')}&max_size=512")
        return urls

    def _on_sample(step: int, sp: Path, ref_paths: list[str] | None = None, sample_label: str | None = None) -> None:
        from PIL import Image
        try:
            with Image.open(sp) as pim:
                data_url = image_data_url(pim.convert("RGB"))
            ref_urls = _ref_data_urls(ref_paths)
            loop.call_soon_threadsafe(
                asyncio.create_task,
                ctx.emit({
                    "type": "sample_preview",
                    "step": step,
                    "image": data_url,
                    "input_image": ref_urls[0] if ref_urls else None,
                    "ref_images": ref_urls or None,
                    "loss": state["last_loss"],
                    "prompt": f"{sample_label or bp.name} — step {step}",
                    "sample_name": sp.name,
                    "sample_path": str(sp),
                }),
            )
        except Exception:
            pass
        loop.call_soon_threadsafe(
            asyncio.create_task,
            ctx.log("info", f"[Model Architect] saved live sample preview at step {step}: {sp}"),
        )

    def _on_stage(stage: str) -> None:
        from latentflow.training.stages import resolve_stage_node
        stage_key = {"sampling": "sample", "decoding": "decode", "training": "optimize"}.get(stage, stage)
        target_id = resolve_stage_node(ctx.plan, stage_key) or node.id
        loop.call_soon_threadsafe(
            asyncio.create_task,
            ctx.emit({"type": "node_pulse", "node_id": target_id, "step": 1, "stage": stage_key}),
        )

    def _on_checkpoint(step: int, ckpt_path: Path, manual: bool) -> None:
        tag = "Manual save completed" if manual else "Scheduled checkpoint saved"
        loop.call_soon_threadsafe(
            asyncio.create_task,
            ctx.log("info", f"[Checkpoint] {tag} at step {step} -> {ckpt_path}"),
        )

    summary = await in_thread(
        lambda: train_from_scratch(
            model,
            out_dir,
            dataset_items=dataset_items,
            latents=latents,
            conditioning=conditioning,
            guides=guides,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            weight_decay=wd,
            optimizer_type=optimizer_type,
            distributed_strategy=distributed_strategy,
            num_gpus=num_gpus,
            precision=precision,
            grad_checkpointing=grad_ckpt,
            ema_decay=ema_decay,
            cond_dropout=cond_dropout,
            cfg_scale=cfg_scale,
            sample_every=sample_every,
            sample_steps=sample_steps,
            save_every=save_every,
            keep_last_checkpoints=keep_last_checkpoints,
            save_optimizer_state=save_optimizer_state,
            resume_from=resume_path,
            decode_vae_path=decode_vae_path,
            validation_samples=custom_val_samples or None,
            track_block_grads=True,
            on_metrics=_on_metrics,
            on_sample=_on_sample,
            on_stage=_on_stage,
            on_checkpoint=_on_checkpoint,
            should_stop=ctx.should_stop,
            should_save_now=ctx.should_save_now,
            clear_save_now=ctx.clear_save_now,
        )
    )
    preview = None
    if summary.get("samples"):
        from PIL import Image
        with Image.open(summary["samples"][-1]) as pim:
            preview = image_data_url(pim.convert("RGB"))
    return NodeResult(
        values={"model": model, "file": Path(summary["weights_path"])},
        label=f"{model.blueprint.name} ({summary['steps_completed']} steps)",
        value=f"loss {summary['initial_loss']:.3f} → {summary['final_loss']:.3f} ({summary['size_mb']} MB)",
        preview=preview,
        details=summary,
    )


@executor("arch_sample")
async def arch_sample(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    from latentflow.architect.trainer import _extract_tensor
    from latentflow.engine.data_pipeline import Item
    from latentflow.execution.core import Encoded
    import torch

    model = _require_compiled(inputs, "Sample From Scratch Model")
    p = node.params
    steps = int(p.get("steps") or 25)
    cfg_scale = float(p.get("cfg_scale", 3.5))
    seed = int(p.get("seed") or 42)
    out_raw = str(p.get("output_path") or f"./workspace/samples/{model.blueprint.name}_sample.png")
    out_path = _resolve_output_path(ctx, out_raw)

    # Check if user configured custom multi-ref Validation Samples on this arch_sample node!
    val_samples = _parse_validation_samples(p, ctx)
    vae_path_str = _detect_vae_path(ctx)
    vae_p = Path(vae_path_str) if vae_path_str else None

    if val_samples and any(s.get("refs") for s in val_samples):
        from PIL import Image
        from latentflow.architect.trainer import _decode_latent_with_flux1_vae, encode_validation_refs

        def _run_multi():
            p0 = next(model.parameters())
            results_list = []
            for idx, vs in enumerate(val_samples):
                vg, vc = encode_validation_refs(
                    model,
                    vs.get("refs") or [],
                    p0.device,
                    vae_p,
                    size_mode=str(vs.get("size_mode") or "match_ref_1"),
                    custom_width=int(vs.get("custom_width") or 1024),
                    custom_height=int(vs.get("custom_height") or 1024),
                )
                g_dev = vg.to(device=p0.device, dtype=p0.dtype) if vg is not None else None
                c_dev = vc.to(device=p0.device, dtype=p0.dtype) if vc is not None else None
                samp = model.sample_euler(batch_size=1, steps=steps, cond=c_dev, guide=g_dev, seed=seed + idx, cfg_scale=cfg_scale)
                target_png = out_path if len(val_samples) == 1 else out_path.with_name(f"{out_path.stem}_{idx}{out_path.suffix}")
                if vae_p is not None and "image" in samp and samp["image"].shape[1] == 16:
                    png_p = _decode_latent_with_flux1_vae(samp["image"], vae_p, target_png)
                else:
                    png_p = render_sample_preview(samp, target_png)
                results_list.append((vs.get("prompt") or f"Sample #{idx + 1}", samp, png_p))
            return results_list

        from urllib.parse import quote
        multi_res = await in_thread(_run_multi)
        encoded_list = []
        preview = None
        for idx, (prompt_txt, samp, png_p) in enumerate(multi_res):
            with Image.open(png_p) as pim:
                data_url = image_data_url(pim.convert("RGB"))
            if preview is None:
                preview = data_url
            refs = val_samples[idx].get("refs") or []
            ref_urls = [f"/api/dataset/image?path={quote(str(rp), safe='')}&max_size=512" for rp in refs if rp]
            await ctx.emit({
                "type": "sample_preview",
                "step": idx + 1,
                "image": data_url,
                "input_image": ref_urls[0] if ref_urls else None,
                "ref_images": ref_urls or None,
                "prompt": prompt_txt,
                "sample_name": png_p.name,
                "sample_path": str(png_p),
            })
            primary = samp.get("image") if "image" in samp else samp.get("video")
            if primary is not None:
                encoded_list.append(Encoded(Item(path=png_p, caption=prompt_txt), {"latent": primary.detach().cpu()}))

        return NodeResult(
            values={"latent": encoded_list or multi_res[-1][1], "prediction": encoded_list or multi_res[-1][1]},
            label=f"Sample ({len(multi_res)} custom)",
            value=f"{steps} Euler steps · {len(multi_res)} ref sample(s)",
            preview=preview,
            details={"count": len(multi_res), "paths": [str(r[2]) for r in multi_res]},
        )

    # Extract optional guide latent / ref_latent conditioning from connected VAE Encoder / Text Encoder!
    guide_t = None
    cond_t = None
    raw_g = inputs.get("guide")
    if isinstance(raw_g, list) and raw_g:
        stem = model.blueprint.stem
        gt = _extract_tensor(raw_g[0], ("guide_latent", "latent"))
        if gt is not None:
            if gt.ndim == 3:
                gt = gt[None]
            if gt.ndim == 4 and (gt.shape[2] != stem.sample_height or gt.shape[3] != stem.sample_width):
                gt = torch.nn.functional.interpolate(gt.float(), size=(stem.sample_height, stem.sample_width), mode="bilinear", align_corners=False)
            guide_t = gt
        rt = _extract_tensor(raw_g[0], ("ref_latent",))
        if rt is not None and stem.cond_dim > 0:
            if rt.ndim == 4 and rt.shape[0] == 1:
                rt = rt[0]
            if rt.ndim == 3:
                if rt.shape[1] != stem.sample_height or rt.shape[2] != stem.sample_width:
                    rt = torch.nn.functional.interpolate(rt[None].float(), size=(stem.sample_height, stem.sample_width), mode="bilinear", align_corners=False)[0]
                pp = max(1, stem.patch_size)
                C_r, H_r, W_r = rt.shape
                gh, gw = H_r // pp, W_r // pp
                tok = rt[:, :gh * pp, :gw * pp].view(C_r, gh, pp, gw, pp).permute(1, 3, 0, 2, 4).contiguous().view(1, gh * gw, C_r * pp * pp)
                if tok.shape[-1] > stem.cond_dim:
                    tok = tok[..., :stem.cond_dim]
                elif tok.shape[-1] < stem.cond_dim:
                    tok = torch.nn.functional.pad(tok, (0, stem.cond_dim - tok.shape[-1]))
                cond_t = tok

    def _run():
        p0 = next(model.parameters())
        g_dev = guide_t.to(device=p0.device, dtype=p0.dtype) if guide_t is not None else None
        c_dev = cond_t.to(device=p0.device, dtype=p0.dtype) if cond_t is not None else None
        samp = model.sample_euler(batch_size=1, steps=steps, cond=c_dev, guide=g_dev, seed=seed, cfg_scale=cfg_scale)
        png = render_sample_preview(samp, out_path)
        return samp, png

    samp, png = await in_thread(_run)
    from PIL import Image
    with Image.open(png) as pim:
        preview = image_data_url(pim.convert("RGB"))
    shapes = {k: list(v.shape) for k, v in samp.items()}

    # Wrap sampled image/video latent as list[Encoded] so it plugs DIRECTLY into LatentFlow's VAE Decoder!
    primary = samp.get("image") if "image" in samp else samp.get("video")
    if primary is not None:
        pred_out: Any = [Encoded(Item(path=png, caption=model.blueprint.name), {"latent": primary.detach().cpu()})]
    else:
        pred_out = samp

    return NodeResult(
        values={"latent": pred_out, "prediction": pred_out},
        label=f"Sample ({model.blueprint.modality})",
        value=f"{steps} Euler steps · seed {seed}",
        preview=preview,
        details={"preview_path": str(png), "shapes": shapes, "seed": seed, "steps": steps},
    )


@executor("arch_export")
async def arch_export(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    model = _require_compiled(inputs, "Export Standalone Model")
    out_raw = str(node.params.get("output_dir") or f"./workspace/models/{model.blueprint.name}")
    out_dir = _resolve_output_path(ctx, out_raw)
    dtype = str(node.params.get("dtype") or "bf16")
    info = await in_thread(lambda: export_standalone_model(model, out_dir, dtype=dtype))
    return NodeResult(
        values={"file": Path(info["weights_path"])},
        label=f"Exported {model.blueprint.name}",
        value=f"{info['size_mb']} MB (safetensors + model.py)",
        details=info,
    )
