"""Streaming calibration of contextual swap roles through the Plato's Key node."""
import asyncio
import hashlib
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from latentflow.core.database import db_insert_metric, db_update_run_progress
from latentflow.training import h3_swap_roles as roles
from latentflow.training.stages import StageReporter
from latentflow.training.telemetry import gpu_state

ROOT = Path(__file__).resolve().parents[3]


async def run_roles(session, plan, node, broadcast, log):
    inputs = {e.target_handle: plan.nodes_by_id[e.source] for e in plan.edges if e.target == node.id}
    enc, data = inputs["donor_encoder"], inputs["text"]
    params = node.params
    if inputs.get("target_encoder", enc).id != enc.id or data.type != "dataset_loader" or params["solver"] != "ridge":
        raise ValueError("Swap roles require a single frozen encoder, instruction JSONL and ridge")
    dest = (ROOT / Path(params["output_path"]).expanduser()).with_suffix(".safetensors")
    if dest.exists():
        raise FileExistsError(dest)
    stages = StageReporter(asyncio.get_running_loop(), plan, session, broadcast)
    stages.nodes["roles"] = node.id
    stages.enter("load_data")
    path = ROOT / Path(data.params["source_uri"]).expanduser()
    groups = await asyncio.to_thread(roles.dataset, path, int(params["max_prompts"]))
    stages.enter("encode_text")
    tok_path = ROOT / Path(params["binding_tokenizer"]).expanduser()
    tokenizer = Tokenizer.from_file(str(tok_path))
    checkpoint = ROOT / Path(enc.params["model_repo_or_path"]).expanduser()
    await log(session, "info", f"Frozen word embeddings · {len(groups['fit'])} train · {len(groups['validation'])} validation")
    key = await asyncio.to_thread(roles.initialize, checkpoint)
    size = 1024
    total = sum((len(rows)+size-1)//size for rows in groups.values())
    step = 0
    gram = rhs = None
    correct = 0
    ridge = float(params["ridge_lambda"])
    for split, rows in groups.items():
        for start in range(0, len(rows), size):
            if session.stop_event.is_set():
                return True
            step += 1
            batch = rows[start:start+size]
            begin = time.perf_counter()
            stages.enter("encode_text", step)
            x = await asyncio.to_thread(roles.features, [w for w, _ in batch], tokenizer, key)
            stages.enter("roles", step)
            labels = torch.tensor([v for _, tags in batch for v in tags])
            y = torch.nn.functional.one_hot(labels, 3).float()
            if split == "fit":
                if gram is None:
                    gram = torch.zeros(x.size(1), x.size(1), dtype=torch.double)
                    rhs = torch.zeros(x.size(1), 3, dtype=torch.double)
                gram.addmm_(x.double().T, x.double())
                rhs.addmm_(x.double().T, y.double())
                key["readout"] = await asyncio.to_thread(roles.solve, gram, rhs, ridge)
            scores = x @ key["readout"]
            loss = (scores-y).square().mean().item()
            matches = (scores.argmax(1) == labels).split([len(w) for w, _ in batch])
            hits = sum(int(t.all()) for t in matches)
            if split == "validation":
                correct += hits
            elapsed = (time.perf_counter()-begin)*1000
            cards = {k: dict(node_id=k, node_type=plan.nodes_by_id[k].type, title=plan.nodes_by_id[k].type,
                             status="active", step_ms=v, primary_label=split, primary_value=f"{hits}/{len(batch)}")
                     for k, v in stages.drain().items()}
            breakdown = {split: dict(label=f"{split} role MSE", raw=loss, weighted=loss, weight=1., color="#14b8a6")}
            metric = dict(type="step_metrics", tab_id=session.tab_id, run_id=session.run_id, step=step,
                          max_steps=total, loss=loss, grad_norm=0., lr=0., psnr=0., step_ms=elapsed,
                          vram_mb=0, sample_name=" ".join(batch[0][0]), sample_path=str(path), block_grads={},
                          per_node=cards, loss_breakdown=breakdown)
            metric.update(gpu_state())
            session.metrics = (session.metrics + [metric])[-200:]
            db_insert_metric(session.run_id, step=step, loss=loss, step_ms=elapsed, loss_breakdown=breakdown)
            db_update_run_progress(session.run_id, current_step=step, max_steps=total, loss=loss)
            await broadcast(metric)
    if session.stop_event.is_set():
        return True
    count = len(groups["validation"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(format=roles.FORMAT, encoder=checkpoint.name, ridge=str(ridge),
                    tokenizer_sha256=hashlib.sha256(tok_path.read_bytes()).hexdigest(),
                    fit=str(len(groups["fit"])), exact=str(correct), validation=str(count))
    save_file(key, str(dest), metadata=metadata)
    await log(session, "info", f"Held-out exact role spans {correct}/{count} ({correct/count:.2%}). Saved {dest.name}")
    return True
