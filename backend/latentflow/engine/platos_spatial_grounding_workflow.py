"""LatentFlow Studio workflow runner for Spatial Grounding + Ref-ID Instance Bridge (SAM 3 / SAM 3.1)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import torch

from latentflow.core.database import db_insert_metric, db_update_run_progress
from latentflow.engine.checkpoint_sync import CheckpointSyncEngine
from latentflow.training.platos_spatial_grounding import train_spatial_grounding_bridge


async def run_spatial_grounding_workflow(
    session,
    plan,
    node,
    donor_repo: str,
    target_repo: str,
    broadcast,
    emit_log,
    reporter,
) -> bool:
    root = Path(__file__).resolve().parents[3]
    params = node.params

    def _resolve(raw_val: str, name: str) -> Path:
        raw = (raw_val or "").strip()
        if not raw:
            raise RuntimeError(f"Configure {name} on the workflow nodes.")
        p = Path(raw).expanduser()
        return p if p.is_absolute() else (root / p)

    if not donor_repo:
        raise RuntimeError("Connect a Donor VLM Encoder (e.g. Molmo-3 4B) to the Plato's Key Calibrator.")
    if not target_repo:
        raise RuntimeError("Connect a Target Segmentation Encoder (SAM 3.1 checkpoint) to the Plato's Key Calibrator.")

    ow_ds_node = next((n for n in plan.nodes_by_id.values() if n.type == "openworld_grounding_dataset"), None)
    ds_node = next((n for n in plan.nodes_by_id.values() if n.type == "dataset_loader"), None)

    arch = str(params.get("spatial_architecture") or "v12_openworld_28x28").strip()
    sam3_ckpt = _resolve(target_repo, "Target Encoder model_repo_or_path")
    base_key_raw = str(params.get("spatial_base_key_path") or params.get("text_base_key_path") or "").strip()
    base_key = _resolve(base_key_raw, "spatial_base_key_path") if base_key_raw else None
    out_path = _resolve(
        str(params.get("output_path") or "./workspace/platos_keys/spatial_grounding_sam3_v12.safetensors"),
        "output_path",
    )

    if arch == "v12_openworld_28x28":
        steps = max(10, int(params.get("spatial_steps") or params.get("text_adapter_steps") or 3200))
        lr_bridge = float(params.get("spatial_lr") if params.get("spatial_lr") is not None else 1.5e-4)
        grad_accum = max(1, int(params.get("spatial_grad_accum") or 4))
        validate_every = max(10, int(params.get("spatial_validate_every") or 100))
    else:
        steps = max(20, int(params.get("text_adapter_steps") or params.get("spatial_steps") or 800))
        lr_bridge = float(params.get("text_proj_lr") if params.get("text_proj_lr") is not None else 1.2e-4)
        grad_accum = max(1, int(params.get("text_grad_accum") or 4))
        validate_every = max(10, int(params.get("text_validate_every") or 50))
    lr_lora = float(params.get("text_adapter_lr") if params.get("text_adapter_lr") is not None else 1.5e-5)
    adapter_blocks = max(1, int(params.get("text_adapter_blocks") or 8))
    max_pairs = max(32, int(params.get("max_prompts") or 1000))
    lora_node = next((n for n in plan.nodes_by_id.values() if n.type == "lora_adapter"), None)
    rank = int((lora_node.params if lora_node else {}).get("rank", 32))

    # Resolve dataset source from OpenWorldGroundingDatasetNode or DatasetLoaderNode
    ow_languages: list[str] | None = None
    ow_max_samples = 0
    if ow_ds_node is not None:
        ow_mode = str(ow_ds_node.params.get("source_mode") or "hf_parquet").strip()
        ow_languages = [x.strip().lower() for x in str(ow_ds_node.params.get("languages") or "en,pt,es,zh,ja").split(",") if x.strip()]
        ow_max_samples = int(ow_ds_node.params.get("max_samples") or 0)
        if ow_mode == "build_refcoco":
            from latentflow.training.platos_spatial_v12 import build_openworld_grounding_dataset

            build_out = _resolve(str(ow_ds_node.params.get("output_dir") or "./workspace/datasets/openworld_v12"), "output_dir")
            translate_n = int(ow_ds_node.params.get("translate_count") or 0)
            dataset_source: Path | str = await asyncio.to_thread(
                build_openworld_grounding_dataset, build_out, donor_repo, translate_n
            )
        else:
            raw_ow = str(ow_ds_node.params.get("dataset_repo_or_path") or "").strip()
            if not raw_ow:
                raise RuntimeError("Configure dataset_repo_or_path on the Open-World Grounding Dataset node.")
            dataset_source = _resolve(raw_ow, "dataset_repo_or_path") if ow_mode == "local_json" else raw_ow
    else:
        ds_raw = str((ds_node.params if ds_node else {}).get("source_uri") or "").strip()
        if arch == "v12_openworld_28x28" and ds_raw and "/" in ds_raw and not Path(ds_raw).expanduser().exists():
            dataset_source = ds_raw
        else:
            dataset_source = _resolve(ds_raw, "Dataset Loader source_uri")

    # Parse donor_layers from connected donor_encoder node (e.g. "16,22,28" -> [16, 22, 28])
    donor_node = None
    for edge in plan.edges:
        if edge.target == node.id and edge.target_handle == "donor_encoder":
            donor_node = plan.nodes_by_id.get(edge.source)
            break
    raw_layers = str((donor_node.params if donor_node else {}).get("layer_indices") or "").strip()
    donor_layers: list[int] | None = None
    if raw_layers:
        parsed = [int(x.strip()) for x in raw_layers.replace(";", ",").split(",") if x.strip().lstrip("-").isdigit()]
        if parsed:
            donor_layers = sorted(set(parsed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loop = asyncio.get_running_loop()

    def send(coro):
        asyncio.run_coroutine_threadsafe(coro, loop).result()

    async def _emit_step(step: int, loss: float, ema: float, lr: float, grad_norm: float, step_ms: float):
        event = {
            "type": "step_metrics",
            "tab_id": session.tab_id,
            "run_id": session.run_id,
            "step": step,
            "max_steps": steps,
            "loss": loss,
            "lr": lr,
            "grad_norm": grad_norm,
            "step_ms": step_ms,
            "per_node": {
                node.id: {
                    "primary_label": "Spatial Grounding Loss",
                    "primary_value": f"{ema:.4f}",
                    "chart_key": "loss",
                    "chart_value": loss,
                    "details": {"ema_loss": round(ema, 4), "step_ms": round(step_ms, 1)},
                }
            },
        }
        session.metrics.append(event)
        db_insert_metric(session.run_id, step=step, loss=loss, lr=lr, grad_norm=grad_norm, step_ms=step_ms)
        db_update_run_progress(session.run_id, current_step=step, max_steps=steps, loss=loss)
        await broadcast(event)
        if step == 1 or step % 10 == 0:
            await emit_log(
                session,
                "info",
                f"[Spatial Grounding SAM3] Step {step}/{steps} | loss={loss:.4f} (ema={ema:.4f}) | lr={lr:.2e} | {step_ms:.0f}ms",
            )

    async def _emit_val(step: int, vm: dict[str, float], align_points: list[dict] | None = None):
        if align_points:
            ev = {
                "type": "step_metrics",
                "tab_id": session.tab_id,
                "run_id": session.run_id,
                "step": step,
                "max_steps": steps,
                "loss": round(1.0 - vm["pos_mask_iou"], 5),
                "lr": lr_bridge,
                "grad_norm": 0.0,
                "step_ms": 0.0,
                "alignment_points": align_points,
                "per_node": {
                    node.id: {
                        "primary_label": "Val Pos IoU",
                        "primary_value": f"{vm['pos_mask_iou']*100:.1f}%",
                        "chart_key": "loss",
                        "chart_value": round(1.0 - vm["pos_mask_iou"], 5),
                        "details": {
                            "pos_mask_iou": f"{vm['pos_mask_iou']*100:.1f}%",
                            "neg_max_peak": f"{vm['neg_max_peak']:.3f}",
                            "neg_fp_rate": f"{vm['neg_fp_rate']*100:.1f}%",
                        },
                    }
                },
            }
            session.metrics.append(ev)
            db_insert_metric(session.run_id, step=step, loss=round(1.0 - vm["pos_mask_iou"], 5), lr=lr_bridge, alignment_points=align_points)
            await broadcast(ev)
        await emit_log(
            session,
            "info",
            f"[Spatial Grounding SAM3 VAL step {step}/{steps}] "
            f"pos_mask_IoU={vm['pos_mask_iou']*100:.1f}% | pos_heat_IoU={vm['pos_heat_iou']*100:.1f}% | "
            f"neg_max_peak={vm['neg_max_peak']:.3f} | neg_FP_rate={vm['neg_fp_rate']*100:.1f}% | "
            f"score={vm['composite_score']:.4f}",
        )

    layers_label = ",".join(f"L{x}" for x in donor_layers) if donor_layers else "meta-default"
    ds_label = dataset_source.name if isinstance(dataset_source, Path) else str(dataset_source)
    await emit_log(
        session,
        "info",
        f"[Spatial Grounding SAM3] Training arch={arch} ({steps} steps, grad_accum={grad_accum}, layers={layers_label}, dataset={ds_label}) → {out_path.name}",
    )

    if arch == "v12_openworld_28x28":
        from latentflow.training.platos_spatial_v12 import train_spatial_grounding_v12

        sam_refiner_res = int(params.get("spatial_sam_refiner_res") or 28)
        freeze_ref = bool(params.get("spatial_freeze_ref_branch", True))
        causal_dual = bool(params.get("spatial_causal_dual_readout", True))
        neg_prob = float(params.get("spatial_neg_prob") if params.get("spatial_neg_prob") is not None else 0.20)
        ml_prob = float(params.get("spatial_multilingual_prob") if params.get("spatial_multilingual_prob") is not None else 0.35)

        best = await asyncio.to_thread(
            train_spatial_grounding_v12,
            donor_model_path=donor_repo,
            sam3_checkpoint=sam3_ckpt,
            base_key_path=base_key,
            dataset_source=dataset_source,
            out_path=out_path,
            steps=steps,
            lr_bridge=lr_bridge,
            grad_accum=grad_accum,
            validate_every=validate_every,
            max_samples=ow_max_samples,
            donor_layers=donor_layers,
            freeze_ref_branch=freeze_ref,
            causal_dual_readout=causal_dual,
            sam_refiner_res=sam_refiner_res,
            neg_prob=neg_prob,
            multilingual_prob=ml_prob,
            languages=ow_languages,
            device=device,
            should_stop=session.stop_event.is_set,
            on_step=lambda s, l, ema, lr, gn, ms: (reporter.clear() if s == 1 else None, send(_emit_step(s, l, ema, lr, gn, ms))),
            on_val=lambda s, vm, ap=None: send(_emit_val(s, vm, ap)),
            on_status=lambda phase, msg, pct, detail="": reporter.report(phase, msg, pct, detail, force=True, log_line=True),
        )
        await emit_log(
            session,
            "info",
            f"[Spatial Grounding SAM3 v12] DONE! Saved → {out_path} | best_score={best['best_score']:.4f}",
        )
    else:
        if base_key is None:
            raise RuntimeError("Configure spatial_base_key_path (or text_base_key_path) for v92_ref_14x14 training.")
        best = await asyncio.to_thread(
            train_spatial_grounding_bridge,
            donor_model_path=donor_repo,
            sam3_checkpoint=sam3_ckpt,
            base_key_path=base_key,
            dataset_source=dataset_source,
            out_path=out_path,
            steps=steps,
            lr_bridge=lr_bridge,
            lr_lora=lr_lora,
            adapter_blocks=adapter_blocks,
            rank=rank,
            grad_accum=grad_accum,
            validate_every=validate_every,
            max_pairs=max_pairs,
            donor_layers=donor_layers,
            device=device,
            should_stop=session.stop_event.is_set,
            on_step=lambda s, l, ema, lr, gn, ms: (reporter.clear() if s == 1 else None, send(_emit_step(s, l, ema, lr, gn, ms))),
            on_val=lambda s, vm, ap=None: send(_emit_val(s, vm, ap)),
            on_status=lambda phase, msg, pct, detail="": reporter.report(phase, msg, pct, detail, force=True, log_line=True),
        )
        await emit_log(
            session,
            "info",
            f"[Spatial Grounding SAM3] DONE! Saved → {out_path} | "
            f"pos_mask_IoU={best['pos_mask_iou']*100:.1f}% | neg_max_peak={best['neg_max_peak']:.3f} | neg_FP={best['neg_fp_rate']*100:.1f}%",
        )
    await CheckpointSyncEngine(plan, session, emit_log).sync_checkpoint(out_path, is_final=True)
    return True
