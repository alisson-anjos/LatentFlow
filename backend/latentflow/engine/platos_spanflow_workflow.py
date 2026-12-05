"""Studio workflow for Plato's Key v2 — Span-Flow Transformer Connector."""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any, Callable

import torch

from latentflow.database import db_insert_metric, db_update_run_progress
from latentflow.engine.calibration_progress import PhaseReporter
from latentflow.engine.checkpoint_sync import CheckpointSyncEngine
from latentflow.engine.platos_key_precached import language_codes, load_targets, target_offsets
from latentflow.engine.platos_text_workflow import load_token_targets
from latentflow.training.platos_quantized_text_adapter import SPEECH_QUOTE
from latentflow.training.platos_spanflow import pair_with_span_pos, train_spanflow_on_aligned_data
from latentflow.vlm.features import TransformersFeatures


def _parse_layers(spec: str) -> list[int]:
    vals = [int(x.strip()) for x in str(spec or "-1").split(",") if x.strip()]
    return vals or [-1]


async def run_spanflow_workflow(
    plan: Any,
    session: Any,
    broadcast: Callable,
    emit_log: Callable,
    node: Any,
    donor_node: Any,
    resolve_local: Callable[[str], str],
) -> bool:
    params = node.params
    reporter = PhaseReporter(session, node.id, broadcast, emit_log, prefix="[Span-Flow v2]")
    source = resolve_local(str((donor_node.params if donor_node else {}).get("model_repo_or_path") or "").strip())
    if not source:
        raise RuntimeError("Span-Flow v2 requires a Donor Text Encoder node with model_repo_or_path.")

    out = Path(resolve_local(str(params.get("output_path") or "./workspace/platos_keys/platos_key_spanflow_v2.safetensors"))).expanduser().resolve()
    out = out.with_suffix(".safetensors")
    vis_key_raw = str(params.get("spanflow_vision_key_path") or "").strip()
    vis_key = Path(resolve_local(vis_key_raw)).expanduser().resolve() if vis_key_raw else None
    if vis_key and not vis_key.is_file():
        raise RuntimeError(f"Span-Flow vision bundle key not found: {vis_key}")

    steps = max(100, int(params.get("spanflow_steps", 3000)))
    batch_size = max(4, int(params.get("spanflow_batch_size", 32)))
    hidden = max(256, int(params.get("spanflow_hidden", 2048)))
    n_heads = max(1, int(params.get("spanflow_heads", 16)))
    lr = float(params.get("spanflow_lr", 0.0005))
    ridge_lambda = float(params.get("ridge_lambda", 10000.0))
    max_target_norm = float(params.get("max_target_norm", 1000.0))
    speech_weight = float(params.get("text_speech_weight", 5.0))
    ref_weight = float(params.get("text_reference_weight", 3.0))
    max_prompts = max(64, int(params.get("max_prompts", 6750)))
    donor_layers = _parse_layers(str((donor_node.params if donor_node else {}).get("layer_indices", "0,12,23,33,39")))
    max_tokens = int((donor_node.params if donor_node else {}).get("max_tokens", 512))

    loop = asyncio.get_running_loop()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def send(coro):
        asyncio.run_coroutine_threadsafe(coro, loop).result()

    # Load targets: either explicit local folder or pre-computed multilingual H3 targets
    folder_raw = str(params.get("text_targets_folder") or "").strip()
    reporter.report("loading", "Loading multilingual teacher targets", 5, f"max={max_prompts}", force=True, log_line=True)
    if folder_raw:
        folder = Path(resolve_local(folder_raw)).expanduser().resolve()
        prompts, states, offsets, val_count = await asyncio.to_thread(load_token_targets, folder)
        fit_prompts, val_prompts = prompts[:-val_count], prompts[-val_count:]
        fit_targets, val_targets = states[:-val_count], states[-val_count:]
        fit_offsets, val_offsets = offsets[:-val_count], offsets[-val_count:]
    else:
        lang_spec = str(params.get("precached_languages") or "all,ref2va")
        prompts_all, targets_all = await asyncio.to_thread(
            load_targets, language_codes(lang_spec), max_prompts, lambda m: send(emit_log(session, "info", m))
        )
        rng = random.Random(42)
        boundary = len(prompts_all) - max(32, int(0.15 * len(prompts_all)))
        fit_idx = list(range(boundary))
        rng.shuffle(fit_idx)
        val_speech = [i for i in range(boundary, len(prompts_all)) if SPEECH_QUOTE.search(prompts_all[i])]
        val_other = [i for i in range(boundary, len(prompts_all)) if not SPEECH_QUOTE.search(prompts_all[i])]
        val_idx = rng.sample(val_speech, min(120, len(val_speech))) + rng.sample(val_other, min(80, len(val_other)))
        fit_prompts = [prompts_all[i] for i in fit_idx]
        fit_targets = [targets_all[i] for i in fit_idx]
        val_prompts = [prompts_all[i] for i in val_idx]
        val_targets = [targets_all[i] for i in val_idx]
        fit_offsets = await asyncio.to_thread(target_offsets, fit_prompts)
        val_offsets = await asyncio.to_thread(target_offsets, val_prompts)

    await emit_log(session, "info", f"[Span-Flow v2] {len(fit_prompts)} fit + {len(val_prompts)} val prompts | layers={donor_layers}")
    reporter.report("extracting", "Extracting donor features once", 15, str(device), force=True, log_line=True)

    def _extract_and_align():
        encoder = TransformersFeatures(source, "bf16", device, donor_layers)

        def _extract_list(ps, label):
            toks = [encoder.tokenize(p, max_tokens) for p in ps]
            feats = []
            for start in range(0, len(ps), 16):
                if session.stop_event.is_set():
                    raise RuntimeError("Span-Flow stopped by the user.")
                grp_ids = [t[0] for t in toks[start:start + 16]]
                try:
                    layers_out = encoder.prefill_states(grp_ids, donor_layers, batch_prompts=True)
                except Exception:
                    layers_out = encoder.batch_states(grp_ids, donor_layers)
                for row in range(len(grp_ids)):
                    feats.append(torch.cat([layers_out[li][row].to(torch.bfloat16) for li in range(len(donor_layers))], dim=-1))
            return feats, [t[1] for t in toks]

        f_fit, s_fit = _extract_list(fit_prompts, "fit")
        f_val, s_val = _extract_list(val_prompts, "val")
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        fit_aligned = [pair_with_span_pos(x, s, y, o, p, max_target_norm) for x, s, y, o, p in zip(f_fit, s_fit, fit_targets, fit_offsets, fit_prompts)]
        val_aligned = [pair_with_span_pos(x, s, y, o, p, max_target_norm) for x, s, y, o, p in zip(f_val, s_val, val_targets, val_offsets, val_prompts)]
        return fit_aligned, val_aligned

    fit_data, val_data = await asyncio.to_thread(_extract_and_align)
    reporter.report("training", "Training Span-Flow v2.1 Transformer", 45, f"{steps} steps", force=True, log_line=True)

    async def metric(step: int, loss: float):
        event = {
            "type": "step_metrics", "tab_id": session.tab_id, "run_id": session.run_id,
            "step": step, "max_steps": steps, "loss": loss, "lr": lr, "grad_norm": 0.0, "step_ms": 0.0,
            "per_node": {node.id: {"primary_label": "Span-Flow", "primary_value": f"{loss:.4f}", "chart_key": "loss", "chart_value": loss, "details": {}}},
        }
        session.metrics.append(event)
        db_insert_metric(session.run_id, step=step, loss=loss, lr=lr)
        db_update_run_progress(session.run_id, current_step=step, max_steps=steps, loss=loss)
        await broadcast(event)
        if step == 1 or step % 250 == 0:
            await emit_log(session, "info", f"[Span-Flow v2] Step {step}/{steps} | loss={loss:.4f}")

    async def val_log(step: int, m: dict[str, float]):
        await emit_log(
            session, "info",
            f"[Span-Flow v2] VAL step {step}/{steps} | r2={m['r2']:.4f} | r2_quotes={m['r2_quotes']:.4f} | "
            f"std_r2_q={m['std_r2_quotes']:.4f} | speech_cos={m['speech_cos']:.4f} | ref_mse={m['ref_mse']:.4f}",
        )

    meta = {
        "donor_model": str((donor_node.params if donor_node else {}).get("model_repo_or_path") or ""),
        "target_model": "Qwen/Qwen3-VL-32B-Instruct",
        "donor_layers": json.dumps(donor_layers),
        "d_donor": str(fit_data[0][0].shape[-1]),
        "d_target": str(fit_data[0][2].shape[-1]),
    }
    await asyncio.to_thread(
        train_spanflow_on_aligned_data,
        fit_data, val_data, out,
        device=device, metadata=meta,
        steps=steps, batch_size=batch_size, hidden=hidden, n_heads=n_heads,
        lr=lr, ridge_lambda=ridge_lambda,
        speech_weight=speech_weight, ref_weight=ref_weight,
        vision_key_path=vis_key,
        validate_every=min(steps, max(100, int(params.get("text_validate_every", 500)))),
        on_step=lambda s, l: (reporter.clear() if s == 1 else None, send(metric(s, l)) if (s == 1 or s % 50 == 0 or s == steps) else None),
        on_validation=lambda s, m: send(val_log(s, m)),
        should_stop=session.stop_event.is_set,
    )
    await emit_log(session, "info", f"[Span-Flow v2] Saved Plato's Key v2 bundle → {out}")
    await CheckpointSyncEngine(plan, session, emit_log).sync_checkpoint(out, is_final=True)
    return True
