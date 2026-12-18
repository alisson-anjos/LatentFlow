"""Single-encoder Plato's Key pilot for paired MiniMax H3 Ref2VA instructions."""
import asyncio
import json
import time
from types import SimpleNamespace
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

from latentflow.core.database import db_insert_metric, db_update_run_progress
from latentflow.engine.data_pipeline import _open_video
from latentflow.models.minimax_h3.text_encoder import load_text_encoder
from latentflow.models.minimax_h3.video_text import Shown, reference_segments
from latentflow.training import platos_binding as binding
from latentflow.training.atlas_trace import ForwardTrace
from latentflow.training.model_atlas import inspect_model

ROOT = Path(__file__).resolve().parents[3]


def media(row):
    if "independent_reference" in row:
        with Image.open(row["independent_reference"]) as source:
            target = source.convert("RGB")
    else:
        # Legacy manifests use the first frame from a target video.
        with _open_video(row["reference"]) as source:
            target = next(source.decode(video=0)).to_image().convert("RGB")
    target.thumbnail((512, 512), Image.Resampling.LANCZOS)
    frames = []
    with _open_video(row["video"]) as source:
        fps = float(source.streams.video[0].average_rate or 24)
        for i, frame in enumerate(source.decode(video=0)):
            if i < round(len(frames)*fps/24):
                continue
            image = frame.to_image().convert("RGB")
            image.thumbnail((512, 512), Image.Resampling.LANCZOS)
            while i >= round(len(frames)*fps/24) and len(frames)<96:
                frames.append(image)
            if len(frames)>=96:
                break
    if not frames:
        raise ValueError("No reference frames")
    return [Shown("image", picture=target), Shown("video", frames=frames)]


@torch.no_grad()
def extract(encoder, row, stop, trace=None):
    sources, teacher = binding.prompts(row)
    prefix = reference_segments(teacher, media(row))[:-1]
    result = []
    for text in [teacher, *sources]:
        if stop():
            return None
        ids = binding.anchors(encoder.tokenizer, text, row["old"], row["new"])
        if trace is not None and len(result) == 1:
            backend = SimpleNamespace(transformer=getattr(encoder, "model", encoder), predict=encoder.encode_segments)
            states, _ = trace.predict(backend, [*prefix, text])
        else:
            states, _ = encoder.encode_segments([*prefix, text])
        result.append(states[ids].float().cpu())
        del states
    return torch.stack(result[1:]), torch.stack([result[0]]*len(sources))


def alignment_points(x, y, key, rows):
    """Use one PCA frame and one candidate per video and role across paraphrases."""
    from latentflow.engine.platos_key_engine import _scatter_plane

    labels, targets = [], []
    for video, row in enumerate(rows):
        for i, _ in enumerate(binding.prompts(row)[0], 1):
            for j, role in enumerate(binding.ROLES):
                labels.append(f"{role} · {row['old']}→{row['new']} · {i}")
                targets.append(video * len(binding.ROLES) + j)
    # Bound the display cost while keeping complete groups of anchors.
    n = min(len(labels), 156)
    raw = x.flatten(0, 1)[:n]
    corrected = binding.project(x, key).flatten(0, 1)[:n]
    teacher = y.flatten(0, 1)[:n]
    plane, = _scatter_plane(torch.cat([raw, corrected, teacher]))
    before, after, target = plane.chunk(3)
    classes = targets[:n]
    candidates = teacher[[classes.index(k) for k in range(max(classes) + 1)]]
    norm = torch.nn.functional.normalize
    hits = (norm(corrected) @ norm(candidates).T).argmax(1) == torch.tensor(classes)
    cosine = torch.nn.functional.cosine_similarity(corrected, teacher)
    return [
        dict(label=labels[i], cos=float(cosine[i]), top1=bool(hits[i]),
             **{prefix + axis: round(float(coords[i, j]), 4)
                for prefix, coords in (("b", before), ("d", after), ("t", target))
                for j, axis in enumerate("xyz")})
        for i in range(n)
    ]


async def run_binding_workflow(session, plan, node, broadcast, log):
    inputs = {e.target_handle: plan.nodes_by_id[e.source] for e in plan.edges if e.target == node.id}
    donor, dataset = inputs["donor_encoder"], inputs["text"]
    if inputs.get("target_encoder", donor).id != donor.id or dataset.type != "dataset_loader":
        raise ValueError("Connect one H3 encoder to both inputs and the pair manifest to Text")
    params = node.params
    if params.get("solver") != "ridge":
        raise ValueError("H3 self binding requires the residual ridge solver")
    manifest = ROOT / Path(dataset.params["source_uri"]).expanduser()
    checkpoint = ROOT / Path(donor.params["model_repo_or_path"]).expanduser()
    tokenizer = ROOT / Path(params.get("binding_tokenizer") or params["precached_tokenizer"]).expanduser()
    out = (ROOT / Path(params["output_path"]).expanduser()).with_suffix(".safetensors")
    evaluation = params.get("binding_eval_key", "").strip()
    if evaluation:
        with safe_open(str(ROOT / Path(evaluation).expanduser()), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("format") != binding.FORMAT or meta.get("encoder") != checkpoint.name:
                raise ValueError("Expected an H3 binding key for this encoder")
            key = {name: f.get_tensor(name) for name in f.keys()}
    elif out.resolve() == checkpoint.resolve() or out.exists():
        raise ValueError(f"Choose an unused key filename: {out.name}")
    async def pulse(n, step):
        await broadcast(dict(type="node_pulse", tab_id=session.tab_id, run_id=session.run_id,
                             node_id=n.id, step=step, stage=n.type))
    await pulse(dataset, 0)
    rows = await asyncio.to_thread(binding.pairs, manifest, int(params["max_prompts"]))
    validation = [row for row in rows if row["split"] == "validation"]
    if evaluation:
        rows = validation
        await log(session, "info", "Validation only. Using the saved key without fitting.")
    await pulse(donor, 0)
    await log(session, "info", f"[Self binding] {len(rows)} pairs. Loading one frozen H3 Qwen3-VL encoder.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = await asyncio.to_thread(load_text_encoder, checkpoint, tokenizer, device, torch.bfloat16)
    encoder.eval().requires_grad_(False)
    session.atlas_interval = int(params.get("atlas_trace_every", 0))
    interval = 0
    groups = {"fit": [], "validation": []}
    try:
        for i, row in enumerate(rows, start=1):
            if session.stop_event.is_set():
                return True
            started = time.perf_counter()
            await pulse(dataset, i)
            await log(session, "info", f"[{i}/{len(rows)}] {row['split']} · {row['old']} → {row['new']}")
            await pulse(donor, i)
            previous, interval = interval, session.atlas_interval
            trace = None
            if interval and (interval != previous or i % interval == 0):
                if session.model_atlas is None:
                    session.model_atlas = await asyncio.to_thread(inspect_model, encoder.model, [])
                trace = ForwardTrace(i, session.model_atlas)
            sample = await asyncio.to_thread(extract, encoder, row, session.stop_event.is_set, trace)
            if sample is None:
                return True
            groups[row["split"]].append(sample)
            mse = (sample[0]-sample[1]).square().mean().item()
            ms = (time.perf_counter()-started)*1000
            vram = int(torch.cuda.memory_allocated()/2**20) if device.type=="cuda" else 0
            metric = dict(type="step_metrics", tab_id=session.tab_id, run_id=session.run_id, step=i,
                          max_steps=len(rows)+1, loss=mse, grad_norm=0., lr=0., psnr=0., step_ms=ms,
                          vram_mb=vram, sample_name=row["instruction"] if "instruction" in row else row["old"],
                          loss_breakdown={"raw":dict(label="Raw anchor MSE", raw=mse, weight=1., weighted=mse, color="#22d3ee")})
            if trace is not None:
                if trace.failed:
                    session.atlas_interval = 0
                    await log(session, "warn", "Ordered capture unavailable. Subsequent capture disabled.")
                else:
                    session.atlas_trace = trace.snapshot()
                    replay = getattr(session, "atlas_replay", None)
                    if replay is not None:
                        replay.append(session.atlas_trace, metric)
                trace = None
            if session.atlas_trace:
                metric["atlas_step"] = session.atlas_trace["step"]
            session.metrics = (session.metrics + [metric])[-200:]
            db_insert_metric(session.run_id, step=i, loss=mse, step_ms=ms, vram_mb=vram,
                             loss_breakdown=metric["loss_breakdown"])
            await broadcast(metric)
            db_update_run_progress(session.run_id, current_step=i, max_steps=len(rows)+1, backend_engine="H3 self binding")
            await broadcast(dict(type="phase_progress", tab_id=session.tab_id, run_id=session.run_id,
                                 phase="calibrating", label=f"Qwen3-VL · {i}/{len(rows)}", percent=100*i/(len(rows)+1),
                                 detail=f"Raw MSE {mse:.4f} · {time.perf_counter()-started:.1f} s"))
    finally:
        del encoder
        if device.type=="cuda":
            torch.cuda.empty_cache()
    if session.stop_event.is_set():
        return True
    await pulse(node, len(rows)+1)
    def stack(group):
        return [torch.cat(items) for items in zip(*groups[group])]
    vx, vy = stack("validation")
    started = time.perf_counter()
    if not evaluation:
        x, y = stack("fit")
        ridge = float(params["ridge_lambda"])
        await log(session, "info", f"Solving residual ridge on {len(x)} instructions, validating on {len(vx)}")
        key = await asyncio.to_thread(binding.solve, x, y, ridge)
    scores = binding.evaluate(vx, vy, key)
    points = await asyncio.to_thread(alignment_points, vx, vy, key, validation)
    if not evaluation:
        metadata = dict(format=binding.FORMAT, solver="residual_dual_ridge", ridge=str(ridge),
                        encoder=checkpoint.name, layer="50", split="held_out_videos",
                        fit_videos=str(len(groups["fit"])), validation_videos=str(len(groups["validation"])),
                        validation=json.dumps(scores, allow_nan=False))
        out.parent.mkdir(parents=True, exist_ok=True)
        save_file(key, str(out), metadata=metadata)
        await log(session, "info", f"Experimental anchor key saved to {out.name}. Swap quality requires rendered comparisons.")
    await log(session, "info", "[Self binding] Held-out MSE · " + " · ".join(f"{k} {v['mse']:.6f}" for k,v in scores.items()))
    ms = (time.perf_counter()-started)*1000
    loss = scores["key"]["mse"]
    step = len(rows)+1
    ev = dict(type="step_metrics", tab_id=session.tab_id, run_id=session.run_id, step=step,
              alignment_points=points, max_steps=step, loss=loss, grad_norm=0., lr=0., psnr=0., step_ms=ms, vram_mb=0,
              per_node={node.id:dict(node_id=node.id,node_type=node.type,title="H3 self binding",status="active",
                                    step_ms=ms,primary_label="Held-out MSE",primary_value=f"{loss:.5f}",
                                    details={k:str(v["mse"]) for k,v in scores.items()})})
    if session.atlas_trace:
        ev["atlas_step"] = session.atlas_trace["step"]
    session.metrics.append(ev)
    db_insert_metric(session.run_id, step=step, loss=loss, step_ms=ms, alignment_points=points)
    db_update_run_progress(session.run_id, current_step=step, max_steps=step, loss=loss)
    await broadcast(dict(type="phase_progress", tab_id=session.tab_id,run_id=session.run_id, phase="",label="",percent=100,detail=""))
    await broadcast(ev)
    return True
