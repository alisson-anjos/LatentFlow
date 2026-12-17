"""Trainer for agent world models (modality "world_model"): JEPA prediction + SIGReg + policy + taught heads.

Emits the same callbacks as `trainer.train_from_scratch` (on_metrics / on_sample / on_stage / on_checkpoint), so the
Train Model From Scratch node, the Telemetry Dock, live node pulses and checkpoints work unchanged.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Callable

import torch

from latentflow.engine.episodes import EpisodeSet

from .world_model import WorldModelArchitecture, effective_rank

TERM_COLORS = {"prediction": "#2dd4bf", "sigreg": "#a78bfa", "policy": "#fb923c"}


def episode_batch(model: WorldModelArchitecture, data: EpisodeSet, batch_size: int, length: int, split: str,
                  device: torch.device, rng: random.Random, extras: list[str] | tuple[str, ...] = ()) -> dict[str, torch.Tensor]:
    """A batch in the names the model expects: its sensors, 'action', 'imitate', 'signal' and its extra heads; each
    name in `extras` is added as 'raw:<name>' (probe targets read from the same windows)."""
    raw = data.sample(batch_size, length, split, device, rng)
    r = data.roles
    batch = {s.name: raw[s.name] for s in model.sensors}
    if r.get("action"):
        batch["action"] = raw[r["action"][0]]
    if r.get("imitate"):
        batch["imitate"] = raw[r["imitate"][0]]
    if r.get("signal"):
        batch["signal"] = raw[r["signal"][0]][..., 0]
    for s in model.heads_spec:
        if s.name in raw:
            batch[s.name] = raw[s.name]
    for k in extras:
        if k in raw:
            batch[f"raw:{k}"] = raw[k]
    return batch


def check_compatible(model: WorldModelArchitecture, data: EpisodeSet) -> None:
    for s in model.sensors:
        if s.name not in data.dims:
            raise ValueError(f"the model's sensor '{s.name}' is not an observation of the dataset ({data.sensor_spec()})")
        if data.dims[s.name] != s.dim:
            raise ValueError(f"sensor '{s.name}': the model expects {s.dim} values per step, the dataset has {data.dims[s.name]}")
    if model.action_dim and data.roles.get("action") and data.dims[data.roles["action"][0]] != model.action_dim:
        raise ValueError(f"action size: model {model.action_dim}, dataset {data.dims[data.roles['action'][0]]}")
    for s in model.heads_spec:
        if s.name in data.dims and data.dims[s.name] != s.dim:
            raise ValueError(f"head '{s.name}': model {s.dim} values, dataset {data.dims[s.name]}")


def render_curves(history: list[dict[str, float]], out_path: Path, title: str) -> Path:
    """A small line chart of validation prediction error per horizon, SIGReg and policy error over training steps."""
    from PIL import Image, ImageDraw

    W, H, pad = 720, 360, 46
    im = Image.new("RGB", (W, H), (17, 20, 27))
    d = ImageDraw.Draw(im)
    d.text((pad, 10), title, fill=(229, 231, 235))
    keys = [k for k in history[-1] if k != "step"] if history else []
    if len(history) < 2 or not keys:
        d.text((pad, H // 2), "collecting validation points…", fill=(156, 163, 175))
        im.save(out_path)
        return out_path
    steps = [h["step"] for h in history]
    vals = [h[k] for h in history for k in keys if h.get(k) is not None and math.isfinite(h[k]) and h[k] > 0]
    if not vals:
        im.save(out_path)
        return out_path
    lo, hi = math.log10(min(vals)), math.log10(max(vals))           # log scale: terms differ by orders of magnitude
    hi = hi if hi > lo else lo + 1e-6
    palette = [(45, 212, 191), (56, 189, 248), (129, 140, 248), (192, 132, 252), (244, 114, 182), (251, 146, 60),
               (250, 204, 21), (163, 230, 53)]
    x = lambda s: pad + (W - 2 * pad) * (s - steps[0]) / max(1, steps[-1] - steps[0])
    y = lambda v: H - pad - (H - 2 * pad) * (math.log10(max(v, 1e-12)) - lo) / (hi - lo)
    d.rectangle([pad, pad, W - pad, H - pad], outline=(55, 65, 81))
    for i, k in enumerate(keys):
        pts = [(x(h["step"]), y(h[k])) for h in history if h.get(k) is not None and math.isfinite(h[k]) and h[k] > 0]
        if len(pts) > 1:
            d.line(pts, fill=palette[i % len(palette)], width=2)
        d.text((W - pad - 150, pad + 6 + 13 * i), f"{k} {history[-1].get(k, float('nan')):.4f}", fill=palette[i % len(palette)])
    d.text((pad, H - pad + 8), f"step {steps[0]}", fill=(156, 163, 175))
    d.text((W - pad - 70, H - pad + 8), f"step {steps[-1]}", fill=(156, 163, 175))
    d.text((4, pad), f"{10 ** hi:.3g}", fill=(156, 163, 175))
    d.text((4, H - pad - 10), f"{10 ** lo:.3g}", fill=(156, 163, 175))
    d.text((4, H // 2), "log", fill=(156, 163, 175))
    im.save(out_path)
    return out_path


@torch.no_grad()
def evaluate(model: WorldModelArchitecture, data: EpisodeSet, weights: dict[str, float], *, batch_size: int,
             length: int, device: torch.device, amp_dtype: torch.dtype | None, batches: int = 4, seed: int = 1234) -> dict[str, float]:
    """Mean validation terms (unweighted where it matters for reading) and the latent's effective rank."""
    was = model.training
    model.eval()
    rng = random.Random(seed)
    acc: dict[str, float] = {}
    zs = []
    split = "val" if data.seqs["val"] else "train"
    for _ in range(batches):
        b = episode_batch(model, data, batch_size, length, split, device, rng)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model.losses(b, weights)
            zs.append(model.encode({s.name: b[s.name] for s in model.sensors}).reshape(-1, model.blueprint.stem.latent_dim).float())
        for k, v in out.items():
            acc[k] = acc.get(k, 0.0) + float(v) / batches
    acc["_effective_rank"] = effective_rank(torch.cat(zs)[:4096])
    model.train(was)
    return acc


def save_checkpoint(model: WorldModelArchitecture, out_dir: Path, tag: str, extra: dict[str, str] | None = None) -> Path:
    from .codegen import export_standalone_model

    target = out_dir if tag == "final" else out_dir / "checkpoints" / tag
    export_standalone_model(model, target, dtype="fp32", extra_metadata=extra)
    return target / "model.safetensors"


def train_world_model(
    model: WorldModelArchitecture,
    data: EpisodeSet,
    output_dir: str | Path,
    *,
    steps: int = 1000,
    batch_size: int = 32,
    seq_len: int | None = None,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    optimizer_type: str = "AdamW",
    precision: str = "bf16",
    grad_checkpointing: bool = False,
    weights: dict[str, float] | None = None,
    log_every: int = 10,
    sample_every: int = 100,
    save_every: int = 0,
    keep_last_checkpoints: int = 3,
    device_str: str = "auto",
    seed: int = 0,
    on_metrics: Callable[[dict[str, Any]], None] | None = None,
    on_sample: Callable[..., None] | None = None,
    on_stage: Callable[[str], None] | None = None,
    on_checkpoint: Callable[[int, Path, bool], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    should_save_now: Callable[[], bool] | None = None,
    clear_save_now: Callable[[], None] | None = None,
) -> dict[str, Any]:
    from latentflow.engine.optimizers import build_optimizer

    check_compatible(model, data)
    device = torch.device("cuda:0" if (device_str == "auto" and torch.cuda.is_available()) else
                          ("cpu" if device_str == "auto" else device_str))
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision) if device.type == "cuda" else None
    w = {"prediction": 1.0, "sigreg": 0.1, "policy": 1.0, "heads": 1.0, "sigreg_projections": 256.0}
    w.update(weights or {})
    L = int(seq_len or model.blueprint.stem.context_len)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = random.Random(seed)

    model = model.to(device=device, dtype=torch.float32)
    model.grad_checkpointing = bool(grad_checkpointing)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    if optimizer_type == "AdamW":
        opt, opt_label = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay), "AdamW"
    else:
        opt, opt_label = build_optimizer(params, {"optimizer_type": optimizer_type, "learning_rate": lr, "weight_decay": weight_decay})
    warm = min(max(1, steps // 20), 500)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    history: list[dict[str, float]] = []
    samples: list[str] = []
    saved: list[Path] = []
    first_loss = last_loss = float("nan")
    t_start = time.perf_counter()
    step = 0
    for step in range(1, steps + 1):
        if should_stop and should_stop():
            break
        t0 = time.perf_counter()
        if on_stage:
            on_stage("load_data")
        batch = episode_batch(model, data, batch_size, L, "train", device, rng)
        if on_stage:
            on_stage("forward")
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model.losses(batch, w)
        if on_stage:
            on_stage("backward")
        opt.zero_grad(set_to_none=True)
        out["total"].backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if on_stage:
            on_stage("training")
        opt.step()
        sched.step()
        loss = float(out["total"].detach())
        first_loss = loss if step == 1 else first_loss
        last_loss = loss
        if on_metrics:
            breakdown = {k: {"label": k.replace("head:", "head "), "color": TERM_COLORS.get(k, "#facc15"),
                             "raw": float(v), "weight": 1.0, "weighted": float(v)}
                         for k, v in out.items() if k != "total" and not k.startswith("_")}
            on_metrics({
                "step": step, "max_steps": steps, "loss": loss, "grad_norm": gn, "lr": opt.param_groups[0]["lr"],
                "step_ms": (time.perf_counter() - t0) * 1000.0, "optimizer": opt_label,
                "vram_mb": (torch.cuda.max_memory_allocated(device) / 2 ** 20) if device.type == "cuda" else 0.0,
                "loss_breakdown": breakdown,
                "diagnostics": {k[1:]: float(v) for k, v in out.items() if k.startswith("_")},
            })
        if sample_every and (step % sample_every == 0 or step == steps):
            if on_stage:
                on_stage("validate")
            ev = evaluate(model, data, w, batch_size=min(batch_size, 32), length=L, device=device, amp_dtype=amp_dtype)
            point = {"step": float(step)}
            point.update({k: ev[k] for k in ev if k.startswith("_pred_h")})
            point["policy"] = ev.get("policy", float("nan"))
            point["sigreg"] = ev.get("sigreg", float("nan"))
            history.append(point)
            sp = render_curves(history, out_dir / f"validation_{step:06d}.png",
                               f"{model.blueprint.name} validation - eff. rank {ev['_effective_rank']:.1f}, "
                               f"latent std {ev['_latent_std']:.3f}")
            samples.append(str(sp))
            if on_sample:
                on_sample(step, sp, None, f"validation (eff. rank {ev['_effective_rank']:.1f})")
        manual = bool(should_save_now and should_save_now())
        if manual or (save_every and step % save_every == 0 and step < steps):
            if on_stage:
                on_stage("checkpoint")
            p = save_checkpoint(model, out_dir, f"step_{step:06d}")
            saved.append(p)
            if keep_last_checkpoints and len(saved) > keep_last_checkpoints:
                old = saved.pop(0)
                for f in old.parent.glob("*"):
                    f.unlink()
                old.parent.rmdir()
            if on_checkpoint:
                on_checkpoint(step, p, manual)
            if manual and clear_save_now:
                clear_save_now()

    if on_stage:
        on_stage("checkpoint")
    weights_path = save_checkpoint(model, out_dir, "final", {"lf_steps": str(step), "lf_dataset_dims": str(data.dims)})
    final_eval = evaluate(model, data, w, batch_size=min(batch_size, 32), length=L, device=device, amp_dtype=amp_dtype)
    return {
        "steps_completed": step, "initial_loss": first_loss, "final_loss": last_loss,
        "weights_path": str(weights_path), "size_mb": round(weights_path.stat().st_size / 2 ** 20, 2),
        "samples": samples, "validation": {k: round(v, 5) for k, v in final_eval.items()},
        "seconds": round(time.perf_counter() - t_start, 1), "optimizer": opt_label,
    }
