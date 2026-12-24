"""What the UI shows for every training step: per-node cards, the image being trained on, GPU state."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from latentflow.core.types import CompiledPlan
from latentflow.engine.gpu import _query_nvidia_smi_live


@dataclass
class SampleInfo:
    """The training image behind one cached latent."""

    name: str
    path: str
    caption: str
    thumbnail: str  # data URL of exactly what was encoded (after bucket fit and augmentation)
    latent_shape: str
    text_shape: str
    guide_thumbnail: str | None = None
    reference_shapes: tuple[str, ...] = ()
    guide_items: tuple[dict[str, str], ...] = ()
    guide_paths: tuple[Path, ...] = ()
    mask_thumbnail: str | None = None  # the loss mask on the encoded pixels (Masked Loss)
    mask_coverage: float | None = None


def gpu_state() -> dict[str, float]:
    gpus = _query_nvidia_smi_live()
    return {"gpu_temp": gpus[0]["temp_c"], "gpu_power": gpus[0]["power_w"]} if gpus else {}


def reference_makers(plan: CompiledPlan) -> tuple[set[str], dict[str, str]]:
    """Nodes that attach a guide or reference to the items, and the loaders that feed them with the input they feed."""
    from latentflow.streams import STREAMS

    makers = {i for i, n in plan.nodes_by_id.items() if not n.bypassed and n.type in STREAMS and STREAMS[n.type].adds}
    feeders: dict[str, str] = {}
    for maker in makers:
        waiting, seen = [(e.source, e.target_handle) for e in plan.edges if e.target == maker], set()
        while waiting:
            node_id, port = waiting.pop()
            if node_id in seen or node_id not in plan.nodes_by_id:
                continue
            seen.add(node_id)
            if plan.nodes_by_id[node_id].type == "dataset_loader":
                feeders[node_id] = port
            waiting += [(e.source, port) for e in plan.edges if e.target == node_id]
    return makers, feeders


def node_cards(
    plan: CompiledPlan,
    sample: SampleInfo,
    *,
    images: int,
    loss: float,
    grad_norm: float,
    lr: float,
    vram_mb: int,
    step_ms: float,
    load_ms: float,
    stage_ms: dict[str, float],
    terms: dict[str, dict[str, Any]] | None = None,
    control_cards: dict[str, dict[str, Any]] | None = None,
    outputs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Values measured in this step. ``stage_ms`` maps node id to the time spent in its stages;
    ``outputs`` holds what each data node hands on for this sample (training/node_outputs.py)."""

    def card(node_id: str, label: str, value: str, key: str, chart: float, **extra: Any) -> dict[str, Any]:
        return {"primary_label": label, "primary_value": value, "chart_key": key, "chart_value": chart,
                "step_ms": round(stage_ms.get(node_id, 0.0), 1), "load_ms": 0.0, "vram_mb": 0, **extra}

    cards: dict[str, dict[str, Any]] = {}
    makers, feeders = reference_makers(plan)
    for node_id, node in plan.nodes_by_id.items():
        kind = node.type
        spent = round(stage_ms.get(node_id, 0.0), 1)
        if outputs and node_id in outputs and kind != "data_preview":
            cards[node_id] = card(node_id, "Training on", sample.name, "step_ms", spent, **outputs[node_id],
                                  details={"caption": sample.caption or "(empty)", "images": images, "current_file": sample.name})
        elif node_id in feeders:  # the pair is made further on: the loader shows only what it gives to it
            shown = sample.guide_thumbnail if feeders[node_id] == "guide" else sample.thumbnail
            cards[node_id] = card(node_id, "Items", str(images), "step_ms", spent, preview_image=shown,
                                  details={"caption": sample.caption or "(empty)", "images": images})
        elif kind in ("dataset_loader", "load_image", "dataset_augment", "bucket_planner") or node_id in makers:
            cards[node_id] = card(node_id, "Training on", sample.name, "step_ms", spent, preview_image=sample.thumbnail,
                                  guide_image=sample.guide_thumbnail, guide_items=list(sample.guide_items),
                                  details={"caption": sample.caption or "(empty)", "images": images, "current_file": sample.name})
        elif kind == "text_encoder":
            cards[node_id] = card(node_id, "Caption", (sample.caption or "(empty)")[:60], "tokens",
                                  float(len(sample.caption.split())), details={"caption": sample.caption, "embeddings": sample.text_shape})
        elif kind in ("vae_encoder", "latent_cache"):
            refs = sample.reference_shapes
            value = f"{sample.latent_shape} + {len(refs)} ref" if refs else sample.latent_shape
            cards[node_id] = card(node_id, "Latent", value, "step_ms", spent, preview_image=sample.thumbnail,
                                  guide_items=list(sample.guide_items), guide_image=sample.guide_thumbnail,
                                  details={"cached": True, "current_file": sample.name,
                                           **{f"reference {i}": shape for i, shape in enumerate(refs, start=1)}})
        elif kind == "dit_model":
            cards[node_id] = card(node_id, "Forward + backward", f"{spent:.0f} ms", "step_ms", spent, vram_mb=vram_mb,
                                  load_ms=round(load_ms, 1), details={"peak_vram_mb": vram_mb})
        elif kind in ("custom_loss", "trainer_engine"):
            cards[node_id] = card(node_id, "Loss", f"{loss:.5f}", "loss", loss, details={"step_ms": round(step_ms, 1)})
        elif kind == "masked_loss":
            shown = "no mask" if sample.mask_coverage is None else f"{sample.mask_coverage:.0%} trained"
            cards[node_id] = card(node_id, "Mask", shown, "loss", loss, preview_image=sample.mask_thumbnail,
                                  details={"current_file": sample.name})
        elif terms and node_id in terms:
            term = terms[node_id]
            cards[node_id] = card(node_id, term.get("card", "Loss term"), f"{term['raw']:.5f}", "loss", term["raw"],
                                  details={"effective_weight": round(term["weight"], 5), "weighted": round(term["weighted"], 6)})
        elif kind == "loss_mixer":
            cards[node_id] = card(node_id, "Mixed loss", f"{loss:.5f}", "loss", loss,
                                  details={name: f"{t['weighted']:.5f}" for name, t in (terms or {}).items()})
        elif kind == "optimizer":
            cards[node_id] = card(node_id, "Grad Norm", f"{grad_norm:.4f}", "grad_norm", grad_norm, details={"lr": f"{lr:.2e}"})
        elif kind == "lr_scheduler":
            cards[node_id] = card(node_id, "LR", f"{lr:.2e}", "lr", lr)
        elif control_cards and node_id in control_cards:
            info = control_cards[node_id]
            cards[node_id] = card(
                node_id,
                str(info.get("primary_label", kind)),
                str(info.get("primary_value", "")),
                str(info.get("chart_key", "step_ms")),
                float(info.get("chart_value", 0.0)),
                details=info.get("details") or {},
            )
        elif kind == "data_preview":
            cards[node_id] = card(node_id, "Probe", sample.name, "loss", loss, preview_image=sample.thumbnail,
                                  details={"kind": "media", "detected_type": "TRAINING SAMPLE", "shape": sample.latent_shape,
                                           "gallery": [{"name": sample.name, "caption": sample.caption, "src": sample.thumbnail}], "total": 1})
    return cards
