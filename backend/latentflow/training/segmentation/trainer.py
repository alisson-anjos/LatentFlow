"""Training loop for a grounded segmentation graph (frozen VLM + trainable prompt adapter + frozen segmenter).

Frozen: Molmo3 (readout of its native grounding states) and SAM 3.1 (image encoder, prompt-image
encoder, DETR decoder, heads). Trained: only the fusion module, through SAM's frozen forward pass,
with the loss on SAM's output masks and presence. Telemetry goes through callbacks, so the
LatentFlow workflow adapter emits the platform's standard events.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Callable

import torch
from safetensors.torch import load_file, save_file

from latentflow.training.segmentation import data as ss_data
from latentflow.models.segmentation import segmenter_module
from latentflow.models.common.grounding_prompt_adapter import GroundingPromptAdapter
from latentflow.training.segmentation.losses import referring_loss
from latentflow.training.segmentation.metrics import SegMetrics
from latentflow.training.segmentation.pipeline import GroundedSegmentationPipeline


def save_fusion(fusion: GroundingPromptAdapter, path: Path, meta: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {f"fusion.{k}": v.detach().cpu().to(torch.float32) for k, v in fusion.state_dict().items()}
    info = {"format": GroundingPromptAdapter.format_name, **{k: str(v) for k, v in fusion.config().items()}, **meta}
    save_file(sd, str(path), metadata=info)


def load_fusion(path: Path, device: torch.device) -> GroundingPromptAdapter:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        meta = dict(f.metadata() or {})
    fusion = GroundingPromptAdapter(
        d_molmo=int(meta.get("d_molmo", 2560)),
        d_sam=int(meta.get("d_sam", 256)),
        n_query_tokens=int(meta.get("n_query_tokens", 4)),
        hidden=int(meta.get("hidden", 1024)),
    )
    sd = {k[len("fusion.") :]: v for k, v in load_file(str(path)).items() if k.startswith("fusion.")}
    fusion.load_state_dict(sd)
    return fusion.to(device)


def evaluate(
    pipe: GroundedSegmentationPipeline,
    records: list[ss_data.ReferringRecord],
    store: ss_data.CocoImageStore,
    *,
    include_native: bool = True,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, dict[str, float]]:
    """cIoU / mIoU / prec@0.5 of the fused model (top-1, as the RefCOCO protocol) and Molmo3 native."""
    fused, native = SegMetrics(), SegMetrics()
    pipe.fusion.eval()
    with torch.no_grad():
        for rec in records:
            if should_stop and should_stop():
                break
            image = store.open(rec.image_file)
            gt = ss_data.rasterize(rec.polygons, rec.width, rec.height, rec.width, rec.height)
            t0 = time.perf_counter()
            prep = pipe.prepare(image, rec.sentences[0])
            logits, masks, _ = pipe.ground(prep)
            j = int(logits.argmax())
            up = torch.nn.functional.interpolate(masks[j][None, None], size=(rec.height, rec.width), mode="bilinear", align_corners=False)
            pred = (up[0, 0] > 0).cpu().numpy()
            fused.add(pred, gt, (time.perf_counter() - t0) * 1000.0)
            if include_native:
                native.add(pipe.native_mask(prep), gt, prep.readout.total_ms)
    pipe.fusion.train()
    out = {"fused": fused.summary()}
    if include_native:
        out["native"] = native.summary()
    return out


def train_grounded_segmentation(
    *,
    molmo_path: str,
    sam_checkpoint: str | Path,
    segmenter_family: str = "SAM 3.1",
    single_forward: bool = True,
    annotations_root: str | Path,
    images_source: str | Path,
    out_path: Path,
    sources: list[str] | None = None,
    steps: int = 3000,
    batch_size: int = 8,
    lr: float = 2e-4,
    warmup_steps: int = 100,
    negative_prob: float = 0.15,
    loss_weights: dict[str, float] | None = None,
    max_instances: int = 4,
    max_crops: int = 8,
    prompt_tokens: int = 4,
    adapter_hidden: int = 1024,
    validate_every: int = 250,
    val_samples: int = 200,
    max_records: int = 0,
    init_path: Path | None = None,
    optimizer_params: dict[str, Any] | None = None,
    seed: int = 0,
    device: torch.device | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_step: Callable[[dict[str, Any]], None] | None = None,
    on_val: Callable[[int, dict[str, dict[str, float]]], None] | None = None,
    on_status: Callable[[str, str, float, str], None] | None = None,
    on_stage: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    from latentflow.engine.optimizers import build_optimizer
    from latentflow.vlm.molmo3_grounding import Molmo3GroundingReader

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stop = should_stop or (lambda: False)
    status = on_status or (lambda *a, **k: None)
    enter = on_stage or (lambda stage, step=0: None)
    current_step = [0]
    rng = random.Random(seed)
    torch.manual_seed(seed)
    sources = list(sources or ss_data.REFCOCO_SOURCES)

    status("dataset", "Loading RefCOCO-family train split", 0.05, str(annotations_root))
    train = ss_data.load_refcoco_records(annotations_root, sources, ("train",), max_records=max_records)
    val = ss_data.load_refcoco_records(annotations_root, sources, ("validation",))
    store = ss_data.CocoImageStore(images_source)
    train = [r for r in train if r.image_file in store]
    val = ss_data.split_holdout([r for r in val if r.image_file in store], val_samples, seed=1)
    if len(train) < 32:
        raise RuntimeError(f"Only {len(train)} training records have images in {images_source}.")
    status("dataset", f"{len(train)} train refs, {len(val)} validation refs", 0.1, "")

    status("models", "Loading Molmo3 (frozen) and SAM 3.1 (frozen)", 0.15, molmo_path)
    enter("load_model", 0)
    reader = Molmo3GroundingReader(molmo_path, dev, max_crops=max_crops)
    seg = segmenter_module(segmenter_family)
    sam, find_stage = seg.load(sam_checkpoint, dev)
    if init_path and Path(init_path).is_file():
        fusion = load_fusion(Path(init_path), dev)
    else:
        fusion = GroundingPromptAdapter(
            d_molmo=reader.hidden_size, n_query_tokens=prompt_tokens, hidden=adapter_hidden, token_rms=seg.text_token_rms(sam, dev)
        ).to(dev)
    pipe = GroundedSegmentationPipeline(
        reader, sam, find_stage, fusion, dev, max_instances=max_instances, single_forward=single_forward, segmenter=seg
    )
    pipe.on_stage = lambda stage: enter(stage, current_step[0])

    opt_cfg = {"optimizer_type": "AdamW", "learning_rate": lr, "weight_decay": 0.01, **(optimizer_params or {})}
    opt_cfg["learning_rate"] = float(opt_cfg.get("learning_rate") or lr)
    optimizer, opt_label = build_optimizer(fusion.parameters(), opt_cfg)
    base_lr = float(opt_cfg["learning_rate"])
    n_params = sum(p.numel() for p in fusion.parameters() if p.requires_grad)
    status("train", f"Fusion {n_params / 1e6:.2f}M params, {opt_label}", 0.2, "")

    best, ema = -1.0, None
    meta = {"molmo": str(molmo_path), "sources": ",".join(sources)}
    for step in range(1, steps + 1):
        if stop():
            break
        t0 = time.perf_counter()
        current_step[0] = step
        cur_lr = base_lr * min(1.0, step / max(1, warmup_steps)) * (0.5 * (1 + math.cos(math.pi * step / steps)) * 0.95 + 0.05)
        for g in optimizer.param_groups:
            g["lr"] = cur_lr
        optimizer.zero_grad(set_to_none=True)
        parts_acc: dict[str, float] = {}
        loss_acc = 0.0
        for _ in range(batch_size):
            enter("load_data", step)
            rec = rng.choice(train)
            image = store.open(rec.image_file)
            negative = rng.random() < negative_prob
            if negative:
                other = rng.choice(train)
                while other.image_file == rec.image_file:
                    other = rng.choice(train)
                sentence = rng.choice(other.sentences)
            else:
                sentence = rng.choice(rec.sentences)
            prep = pipe.prepare(image, sentence)
            logits, masks, presence = pipe.ground(prep)
            target = None
            if not negative:
                h, w = masks.shape[-2:]
                target = torch.from_numpy(ss_data.rasterize(rec.polygons, rec.width, rec.height, w, h)).to(dev)
            enter("loss", step)
            loss, parts = referring_loss(logits, masks, presence, target, **(loss_weights or {}))
            enter("backward", step)
            (loss / batch_size).backward()
            loss_acc += float(loss.detach()) / batch_size
            for k, v in parts.items():
                parts_acc[k] = parts_acc.get(k, 0.0) + v / batch_size
        enter("optimize", step)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(fusion.parameters(), 1.0))
        optimizer.step()
        ema = loss_acc if ema is None else 0.95 * ema + 0.05 * loss_acc
        if on_step:
            on_step(
                {
                    "step": step,
                    "max_steps": steps,
                    "loss": loss_acc,
                    "ema": ema,
                    "lr": cur_lr,
                    "grad_norm": grad_norm,
                    "step_ms": (time.perf_counter() - t0) * 1000.0,
                    "vram_mb": int(torch.cuda.max_memory_allocated() / 2**20) if dev.type == "cuda" else 0,
                    "loss_breakdown": {k: round(v, 5) for k, v in parts_acc.items()},
                }
            )
        if step % validate_every == 0 or step == steps:
            enter("validate", step)
            result = evaluate(pipe, val, store, include_native=(step == validate_every), should_stop=stop)
            if on_val:
                on_val(step, result)
            score = result["fused"]["cIoU"]
            if score > best:
                best = score
                enter("checkpoint", step)
                save_fusion(fusion, out_path, {**meta, "step": str(step), "val_cIoU": f"{score:.4f}"})
    if best < 0:
        save_fusion(fusion, out_path, {**meta, "step": str(step), "val_cIoU": "nan"})
    return {"best_val_cIoU": best, "out_path": str(out_path), "steps": step}
