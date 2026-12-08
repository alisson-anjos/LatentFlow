"""Run token-level text adapter training through the Studio's normal calibration runner."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import torch

from latentflow.core.database import db_insert_metric, db_update_run_progress
from latentflow.engine.checkpoint_sync import CheckpointSyncEngine


def load_token_targets(folder: Path, *, max_prompts: int = 2048, languages: str = "all,ref2va"):
    """Load paired prompts, offsets and tensors from a local folder or ``hf:<repo_id>`` precached target dataset."""
    raw = str(folder)
    if raw.startswith("hf:"):
        from latentflow.engine.platos_key_precached import (
            FOLDER as DEFAULT_HF_FOLDER,
            TARGET_TOKENIZER,
            load_selected_targets,
            target_offsets,
        )

        repo_id = raw[3:].strip()
        prompts, states = load_selected_targets(languages, max_prompts, repo_id, DEFAULT_HF_FOLDER)
        offsets = target_offsets(prompts, TARGET_TOKENIZER)
        val_n = max(4, min(64, len(prompts) // 12))
        return prompts, states, offsets, val_n

    from safetensors.torch import load_file

    rows = json.loads((folder / "prompts.json").read_text(encoding="utf-8"))
    tensors = load_file(str(folder / "targets.safetensors"))
    groups = {"fit": [], "validation": []}
    seen = set()
    for row in rows:
        prompt, key, offsets = row["prompt"], row["tensor"], row["offsets"]
        if not prompt.strip() or prompt in seen:
            raise ValueError("Text adapter target prompts must be nonempty and unique across splits.")
        seen.add(prompt)
        states = tensors[key]
        if states.ndim != 2 or states.shape[0] != len(offsets):
            raise ValueError(f"{key} does not match its target tokenizer offsets.")
        groups[row["split"]].append((prompt, states, offsets))
    if not groups["fit"] or not groups["validation"]:
        raise ValueError("Text adapter target states require fit and validation rows.")
    prompts, states, offsets = map(list, zip(*(groups["fit"] + groups["validation"])))
    return prompts, states, offsets, len(groups["validation"])


def _extract_live_token_targets(plan, params, *, max_prompts: int, device: torch.device):
    """Extract token-level target states + character offsets directly from a connected target_encoder (e.g. SAM 3.1)."""
    from latentflow.engine.platos_key_engine import (
        _extract_hidden_states,
        _local_or_repo,
        _parse_layers,
        load_calibration_prompts,
    )

    pk_node = next((n for n in plan.nodes_by_id.values() if n.type == "platos_key"), None)
    target_node = None
    if pk_node is not None:
        for e in plan.edges:
            if e.target == pk_node.id and e.target_handle == "target_encoder":
                target_node = plan.nodes_by_id.get(e.source)
                break
    if target_node is None:
        raise RuntimeError("Configure text_targets_folder or connect a Target LLM / VLM encoder for token alignment.")

    ds_node = next((n for n in plan.nodes_by_id.values() if n.type == "dataset_loader"), None)
    prompts, _ = load_calibration_prompts(ds_node.params if ds_node else {}, max_prompts=max_prompts)
    target_prompts = [p.split(" ||| ", 1)[1].strip() if " ||| " in p else p for p in prompts]
    target_repo = _local_or_repo(str(target_node.params.get("model_repo_or_path") or "").strip())
    target_layers = _parse_layers(str(target_node.params.get("layer_indices") or "-1"))
    max_len = int(target_node.params.get("max_tokens") or 32)
    precision = str(target_node.params.get("quantization") or "bf16")
    offsets_out: list = []
    states, _ = _extract_hidden_states(
        target_repo,
        target_prompts,
        target_layers,
        align_mode="token",
        device=str(device),
        max_length=max_len,
        precision=precision,
        batch_size=64,
        feature_backend="auto",
        offsets_out=offsets_out,
    )
    val_n = max(16, min(256, len(prompts) // 10))
    return prompts, states, offsets_out, val_n


async def run_token_text_workflow(session, plan, node, source, adapter_node, broadcast, emit_log, reporter):
    from latentflow.training.platos_quantized_text_adapter import train_quantized_text_adapter

    root = Path(__file__).resolve().parents[3]
    params = node.params

    def path(name, required=True):
        raw = str(params.get(name) or "").strip()
        if not raw:
            if required:
                raise RuntimeError(f"Configure {name} on the Plato's Key Calibrator.")
            return None
        value = Path(raw).expanduser()
        return value if value.is_absolute() else root / value

    if not source:
        raise RuntimeError("Connect a Donor Text Encoder for token alignment.")
    raw_targets = str(params.get("text_targets_folder") or "").strip()
    if raw_targets.startswith("hf:"):
        folder = Path(raw_targets)
    elif raw_targets:
        folder = path("text_targets_folder")
    else:
        folder = None
    base = path("text_base_key_path")
    out = path("output_path").with_suffix(".safetensors")
    warm = path("text_warm_start_key", required=False)
    if warm and warm.resolve() == out.resolve():
        raise RuntimeError("Choose a separate output file from the warm-start adapter.")
    steps = max(1, int(params.get("text_adapter_steps", 600)))
    lr = float(params.get("text_adapter_lr", 0.00003))
    contrastive_weight = float(params.get("text_contrastive_weight", 18.0))
    adapter_blocks = max(1, int(params.get("text_adapter_blocks", 1)))
    speech_weight = float(params.get("text_speech_weight", 1.0))
    cosine_weight = float(params.get("text_cosine_weight", 0.0))
    rl_alignment = bool(params.get("text_rl_alignment", False))
    rl_temperature = float(params.get("text_rl_temperature", 1.0))
    joint_projection = bool(params.get("text_joint_projection", False))
    proj_lr = float(params.get("text_proj_lr", 0.0005))
    grad_accum = max(1, int(params.get("text_grad_accum", 1)))
    max_target_norm = float(params.get("max_target_norm", 0.0))
    if not contrastive_weight >= 0.0:
        raise ValueError("Contrastive weight must be nonnegative.")
    rank = int(adapter_node.params.get("rank", 32)) if adapter_node else 32
    loop = asyncio.get_running_loop()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    max_prompts = max(16, int(params.get("max_prompts", 2048) or 2048))
    langs = str(params.get("precached_languages", "all,ref2va") or "all,ref2va")
    db_update_run_progress(session.run_id, current_step=0, max_steps=steps, loss=0.0)
    if folder is not None:
        reporter.report("loading", "Loading token alignment targets", 5, str(folder), force=True, log_line=True)
        prompts, states, offsets, validation = await asyncio.to_thread(
            load_token_targets, folder, max_prompts=max_prompts, languages=langs
        )
    else:
        reporter.report("loading", "Extracting live token targets from target encoder", 5, "live", force=True, log_line=True)
        prompts, states, offsets, validation = await asyncio.to_thread(
            _extract_live_token_targets, plan, params, max_prompts=max_prompts, device=device
        )
    await emit_log(session, "info", f"[PK-LoRA Text] {len(prompts)-validation} fit and {validation} held-out prompts | rank {rank}")
    reporter.report("loading", "Loading donor and validating baseline", 10, str(device), force=True, log_line=True)

    def send(coro):
        asyncio.run_coroutine_threadsafe(coro, loop).result()

    async def metric(step, loss, alignment_points=None):
        stage = "Training" if alignment_points is None else "Validation"
        event = {"type": "step_metrics", "tab_id": session.tab_id, "run_id": session.run_id,
                 "step": step, "max_steps": steps, "loss": loss, "lr": lr, "grad_norm": 0.0, "step_ms": 0.0,
                 "alignment_points": alignment_points or [],
                 "per_node": {node.id: {"primary_label": stage, "primary_value": f"{loss:.5f}",
                                       "chart_key": "loss", "chart_value": loss, "details": {}}}}
        session.metrics.append(event)
        db_insert_metric(session.run_id, step=step, loss=loss, lr=lr, alignment_points=alignment_points)
        db_update_run_progress(session.run_id, current_step=step, max_steps=steps, loss=loss)
        await broadcast(event)
        if alignment_points is None and (step == 1 or step % 10 == 0):
            await emit_log(session, "info", f"[PK-LoRA Text] Step {step}/{steps} | MSE={loss:.5f}")

    async def validation_log(step, mse, references):
        parts = [f"MSE={mse:.5f}"]
        if "cosine" in references:
            parts.append(f"cos={references['cosine']['mean']:.4f}")
        if "match" in references:
            m = references["match"]
            parts.append(f"top1_match={m['top1']:.1%} ({m['matched']}/{m['total']})")
        if "eos" in references:
            e = references["eos"]
            parts.append(f"eos_cos={e['cosine']:.4f} (norm_err={e['norm_err']:.3f})")
        if "speech" in references:
            sp = references["speech"]
            parts.append(f"speech_MSE={sp['mse']:.5f} (cos={sp['cosine']:.4f}, {sp['tokens']} toks)")
        if "contrastive" in references:
            score = references["contrastive"]
            parts.append(f"ref_acc={score['accuracy']:.2%} ({score['pairs']} pairs, margin={score['mean_margin']:.5f})")
        await emit_log(session, "info", f"[PK-LoRA Text] Validation step {step}/{steps} | " + " | ".join(parts))
        for label, item in references.items():
            if label != "speech" and "mse" in item:
                await emit_log(session, "info", f"[PK-LoRA Text] {label}: MSE={item['mse']:.5f}, tokens={item['tokens']}")

    await asyncio.to_thread(
        train_quantized_text_adapter, source, base, out, prompts, states, offsets,
        device=device, steps=steps, rank=rank, lr=lr, validation_count=validation,
        reference_weight=float(params.get("text_reference_weight", 3.0)),
        contrastive_weight=contrastive_weight,
        adapter_blocks=adapter_blocks,
        speech_weight=speech_weight,
        cosine_weight=cosine_weight,
        rl_alignment=rl_alignment,
        rl_temperature=rl_temperature,
        joint_projection=joint_projection,
        proj_lr=proj_lr,
        grad_accum=grad_accum,
        max_target_norm=max_target_norm,
        max_tokens=int(params.get("text_max_tokens", 512)), warm_start=warm,
        validate_every=min(steps, max(1, int(params.get("text_validate_every", 150)))),
        should_stop=session.stop_event.is_set,
        on_step=lambda step, loss: (reporter.clear() if step == 1 else None, send(metric(step, loss))),
        on_validation=lambda step, mse, refs: send(validation_log(step, mse, refs)),
        on_alignment=lambda step, mse, points: send(metric(step, mse, points)),
        on_status=lambda phase, msg, pct, detail="": reporter.report(phase, msg, pct, detail, force=True, log_line=True),
    )
    await emit_log(session, "info", f"[PK-LoRA Text] Saved best validated adapter → {out}")
    await CheckpointSyncEngine(plan, session, emit_log).sync_checkpoint(out, is_final=True)
    return True
