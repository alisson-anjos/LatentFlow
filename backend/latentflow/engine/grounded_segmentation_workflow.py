"""Trainer Engine path for graphs with a Segmentation Model: train the prompt adapter between frozen models.

The graph is made of generic nodes:

    Dataset Loader (referring_annotations) ─┐
    LLM / VLM Encoder (readout: grounding_heads) ─> Tensor Adapter (grounding_prompt_tokens)
        ─> Segmentation Model (frozen) ─> Segmentation Loss ─> Trainer Engine (+ Optimizer)

Only the Tensor Adapter learns. Telemetry, metrics and run bookkeeping use the platform's standard
``step_metrics`` events, so the Telemetry Dock, charts and run history work as for any training.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import torch

from latentflow.core.database import db_insert_metric, db_update_run_progress
from latentflow.engine.download_progress import LivePhaseReporter
from latentflow.training.stages import StageReporter
from latentflow.engine.training_gate import is_grounded_segmentation_graph  # noqa: F401  (re-exported for the runner)

MOLMO_DEFAULT_REPO = "allenai/Molmo3-4B"
_TERMS = {"mask": ("Mask (focal + dice)", "#2dd4bf", "mask_weight"),
          "score": ("Query Scores (focal)", "#f59e0b", "score_weight"),
          "presence": ("Presence (BCE)", "#a78bfa", "presence_weight")}


def loss_breakdown(parts: dict[str, float], weights: dict[str, float]) -> dict[str, dict[str, Any]]:
    """The per-term snapshot the Telemetry Dock draws: label, colour, raw value, weight and weighted value."""
    out = {}
    for key, raw in parts.items():
        label, color, wkey = _TERMS.get(key, (key, "#94a3b8", ""))
        weight = float(weights.get(wkey, 1.0))
        out[key] = {"label": label, "color": color, "raw": round(raw, 5), "weight": weight, "weighted": round(raw * weight, 5)}
    return out


def _first(plan, node_type: str):
    return next((n for n in plan.nodes_by_id.values() if n.type == node_type), None)


def _resolve(root: Path, raw: str) -> Path:
    p = Path(str(raw or "").strip()).expanduser()
    return p if p.is_absolute() else root / p


def _vlm_source(node) -> str:
    raw = str(node.params.get("model_repo_or_path") or "").strip()
    if raw:
        return raw
    if "molmo" in str(node.params.get("encoder_arch", "")).lower():
        return MOLMO_DEFAULT_REPO
    raise RuntimeError("LLM / VLM Encoder: set 'HF Repo / Local Path' to a VLM with grounding heads (e.g. allenai/Molmo3-4B).")


def collect_config(plan, root: Path) -> dict[str, Any]:
    """Read the generic nodes into the trainer's arguments, with a clear error for each missing piece."""
    ds, enc, adapter = _first(plan, "dataset_loader"), _first(plan, "text_encoder"), _first(plan, "tensor_adapter")
    seg, loss, trainer = _first(plan, "segmentation_model"), _first(plan, "segmentation_loss"), _first(plan, "trainer_engine")
    opt = _first(plan, "optimizer")
    if ds is None or str(ds.params.get("data_format")) != "referring_annotations":
        raise RuntimeError("Connect a Dataset Loader with Data Format 'referring_annotations'.")
    source = str(ds.params.get("source_type") or "local_folder")
    if source not in ("local_folder", "huggingface"):
        raise RuntimeError("Dataset Loader: annotation tables come from a folder on this machine or from Hugging Face.")
    if enc is None or str(enc.params.get("readout_mode")) != "grounding_heads":
        raise RuntimeError("Connect an LLM / VLM Encoder with Readout 'grounding_heads'.")
    if adapter is None or str(adapter.params.get("adapter_kind")) != "grounding_prompt_tokens":
        raise RuntimeError("Connect a Tensor Adapter with Transform Architecture 'grounding_prompt_tokens'.")
    if loss is None:
        raise RuntimeError("Connect a Segmentation Loss to the Segmentation Model.")
    tp, lp, ap = trainer.params, loss.params, adapter.params
    out_dir = _resolve(root, str(tp.get("output_dir") or "./workspace/runs"))
    out_name = str(tp.get("output_name") or "grounding_prompt_adapter").strip() or "grounding_prompt_adapter"
    opt_params = dict(opt.params) if opt is not None else {"optimizer_type": "AdamW", "learning_rate": 2e-4}
    init_raw = str(ap.get("init_from") or "").strip()
    if seg.params.get("library_path"):
        import os

        os.environ["SAM3_LIB_PATH"] = str(_resolve(root, str(seg.params["library_path"])))
    return {
        "molmo_path": _vlm_source(enc),
        "sam_checkpoint": _resolve(root, str(seg.params.get("checkpoint") or "")),
        "segmenter_family": str(seg.params.get("family") or "SAM 3.1"),
        "annotations_source": source,
        "annotations_uri": str(ds.params.get("source_uri") or ""),
        "annotations_root": _resolve(root, str(ds.params.get("source_uri") or "")) if source == "local_folder" else None,
        "images_source": _resolve(root, str(ds.params.get("referring_images") or "")),
        "sources": [s.strip() for s in str(ds.params.get("referring_sets") or "").split(",") if s.strip()],
        "out_path": out_dir / f"{out_name}.safetensors",
        "steps": max(1, int(tp.get("max_steps") or 100)),
        "batch_size": max(1, int(tp.get("grad_accum") or 1)),
        "validate_every": max(1, int(tp.get("save_every_steps") or 500)),
        "negative_prob": float(lp.get("negative_probability", 0.15)),
        "loss_weights": {k: float(lp.get(k, d)) for k, d in (("mask_weight", 1.0), ("score_weight", 1.0), ("presence_weight", 0.5))},
        "single_forward": bool(enc.params.get("grounding_single_forward", True)),
        "max_crops": int(enc.params.get("grounding_max_crops") or 8),
        "prompt_tokens": int(ap.get("prompt_tokens") or 4),
        "adapter_hidden": int(ap.get("adapter_hidden") or 1024),
        "init_path": _resolve(root, init_raw) if init_raw else None,
        "optimizer_params": opt_params,
        "loss_node_id": loss.id,
        "adapter_node_id": adapter.id,
        "trainer_node_id": trainer.id,
    }


_TIMING_LABELS = {
    "dataset_loader": "Load / Rasterise",
    "text_encoder": "VLM Grounding Readout",
    "tensor_adapter": "Prompt Adapter (fwd + bwd)",
    "segmentation_model": "Segmenter (encode + decode)",
    "optimizer": "Optimizer Step",
}


def _timing_cards(stage_ms: dict[str, float], plan, skip: str, batch: int) -> dict[str, dict[str, Any]]:
    """Measured milliseconds each node spent in the last step (per sample), as node badges."""
    cards = {}
    for node_id, ms in stage_ms.items():
        node = plan.nodes_by_id.get(node_id)
        if node is None or node_id == skip or node.type not in _TIMING_LABELS:
            continue
        per = ms / max(1, batch) if node.type != "optimizer" else ms
        cards[node_id] = {"primary_label": _TIMING_LABELS[node.type], "primary_value": f"{per:.0f} ms",
                          "chart_key": "ms", "chart_value": round(per, 2),
                          "details": {"ms_per_sample" if node.type != "optimizer" else "ms_per_step": round(per, 1)}}
    return cards


async def run_grounded_segmentation(session, plan, broadcast, emit_log) -> bool:
    from latentflow.training.segmentation.trainer import train_grounded_segmentation

    root = Path(__file__).resolve().parents[3]
    cfg = collect_config(plan, root)
    loop = asyncio.get_running_loop()
    reporter = LivePhaseReporter(loop, session, broadcast, emit_log)
    stages = StageReporter(loop, plan, session, broadcast)
    steps = cfg["steps"]
    batch = cfg["batch_size"]

    def send(coro) -> None:
        asyncio.run_coroutine_threadsafe(coro, loop).result()

    # the latest training numbers, repeated on validation events (the dock reads loss / lr from every event)
    last_step: dict[str, Any] = {"loss": 0.0, "lr": 0.0, "grad_norm": 0.0, "step_ms": 0.0, "vram_mb": 0}

    async def _step(m: dict[str, Any]) -> None:
        last_step.update({k: m[k] for k in ("loss", "lr", "grad_norm", "step_ms", "vram_mb")})
        event = {
            "type": "step_metrics",
            "tab_id": session.tab_id,
            "run_id": session.run_id,
            **{k: m[k] for k in ("step", "max_steps", "loss", "lr", "grad_norm", "step_ms", "vram_mb")},
            "loss_breakdown": loss_breakdown(m["loss_breakdown"], cfg["loss_weights"]),
            "per_node": {
                **_timing_cards(m.get("stage_ms") or {}, plan, cfg["loss_node_id"], batch),
                cfg["loss_node_id"]: {
                    "primary_label": "Segmentation Loss",
                    "primary_value": f"{m['ema']:.4f}",
                    "chart_key": "loss",
                    "chart_value": m["loss"],
                    "details": {**m["loss_breakdown"], "ema": round(m["ema"], 4), "step_ms": round(m["step_ms"], 1)},
                }
            },
        }
        session.metrics.append(event)
        db_insert_metric(session.run_id, step=m["step"], loss=m["loss"], lr=m["lr"], grad_norm=m["grad_norm"], step_ms=m["step_ms"])
        db_update_run_progress(session.run_id, current_step=m["step"], max_steps=steps, loss=m["loss"])
        await broadcast(event)
        if m["step"] == 1 or m["step"] % 10 == 0:
            parts = " ".join(f"{k}={v:.4f}" for k, v in m["loss_breakdown"].items())
            await emit_log(session, "info", f"[Segmentation] step {m['step']}/{steps} loss={m['loss']:.4f} (ema {m['ema']:.4f}) {parts} lr={m['lr']:.2e} {m['step_ms']:.0f} ms")

    async def _val(step: int, result: dict[str, dict[str, float]]) -> None:
        fused = result["fused"]
        details = {f"val_{k}": round(v, 4) for k, v in fused.items()}
        if "native" in result:
            details.update({f"native_{k}": round(v, 4) for k, v in result["native"].items()})
        event = {
            "type": "step_metrics",
            "tab_id": session.tab_id,
            "run_id": session.run_id,
            "step": step,
            "max_steps": steps,
            **last_step,
            "per_node": {
                cfg["trainer_node_id"]: {
                    "primary_label": "Validation cIoU",
                    "primary_value": f"{fused['cIoU'] * 100:.1f}%",
                    "chart_key": "val_ciou",
                    "chart_value": fused["cIoU"],
                    "details": details,
                }
            },
        }
        session.metrics.append(event)
        await broadcast(event)
        line = " ".join(f"{k}={v:.4f}" for k, v in fused.items())
        native = result.get("native")
        extra = f" | VLM native: cIoU={native['cIoU']:.4f} mIoU={native['mIoU']:.4f}" if native else ""
        await emit_log(session, "info", f"[Segmentation VAL step {step}] {line}{extra}")

    if cfg["annotations_source"] == "huggingface":
        from latentflow.engine.dataset_sources import fetch_annotation_tables

        notes: list[str] = []
        stages.enter("load_data", 0)
        cfg["annotations_root"], cfg["sources"] = await asyncio.to_thread(
            fetch_annotation_tables, cfg["annotations_uri"], root / "workspace" / "datasets" / "hf_annotations", notes.append)
        for note in notes:
            await emit_log(session, "info", f"[Dataset] {note}")
    await emit_log(session, "info", f"[Segmentation] {steps} steps x {cfg['batch_size']} samples -> {cfg['out_path']}")
    result = await asyncio.to_thread(
        train_grounded_segmentation,
        molmo_path=cfg["molmo_path"],
        sam_checkpoint=cfg["sam_checkpoint"],
        segmenter_family=cfg["segmenter_family"],
        single_forward=cfg["single_forward"],
        annotations_root=cfg["annotations_root"],
        images_source=cfg["images_source"],
        out_path=cfg["out_path"],
        sources=cfg["sources"] or None,
        steps=steps,
        batch_size=cfg["batch_size"],
        negative_prob=cfg["negative_prob"],
        loss_weights=cfg["loss_weights"],
        validate_every=cfg["validate_every"],
        max_crops=cfg["max_crops"],
        prompt_tokens=cfg["prompt_tokens"],
        adapter_hidden=cfg["adapter_hidden"],
        init_path=cfg["init_path"],
        optimizer_params=cfg["optimizer_params"],
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        should_stop=session.stop_event.is_set,
        on_step=lambda m: send(_step({**m, "stage_ms": stages.drain()})),
        on_stage=stages.enter,
        on_val=lambda s, r: send(_val(s, r)),
        on_status=lambda phase, msg, pct, detail="": reporter.report(phase, msg, pct, detail, force=True, log_line=True),
    )
    await emit_log(session, "info", f"[Segmentation] done: best validation cIoU {result['best_val_cIoU']:.4f} -> {result['out_path']}")
    return True
