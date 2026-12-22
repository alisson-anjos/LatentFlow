"""Dataset preparation and causal language-model objectives."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from itertools import islice, groupby
from pathlib import Path

import torch
import torch.nn.functional as F


def records(path: Path, limit: int):
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=min(limit, 1024)):
            yield from batch.to_pylist()
    else:
        with path.open(encoding="utf-8-sig") as source:
            for line in source:
                if line.strip():
                    yield json.loads(line) if path.suffix.lower() == ".jsonl" else {"text": line.strip()}


def load_rows(raw, resolve, limit):
    if not raw:
        raise ValueError("Choose a dataset file or hf://owner/repo/file")
    if raw.startswith("hf://"):
        from huggingface_hub import hf_hub_download
        owner, repo, file = raw[5:].split("/", 2)
        path = Path(hf_hub_download(f"{owner}/{repo}", file, repo_type="dataset"))
    else:
        path = resolve(raw)
    paths = sorted(path.glob("*")) if path.is_dir() else [path]
    rows = []
    for file in paths:
        if file.suffix.lower() not in {".jsonl", ".parquet", ".txt", ".md"}:
            continue
        for row in islice(records(file, limit), limit - len(rows)):
            if not isinstance(row, dict):
                raise ValueError(f"{file.name}: expected a JSON object")
            if row.get("image") and isinstance(row["image"], str):
                image = (file.parent / row["image"]).resolve()
                if not image.is_relative_to(file.parent.resolve()):
                    raise ValueError("Image must be inside the dataset directory")
                row["image"] = str(image)
            rows.append(row)
        if len(rows) == limit:
            break
    if not rows:
        raise ValueError("Empty or unsupported language dataset")
    return rows


def messages(row):
    if "messages" in row:
        return row["messages"]
    if "conversations" in row:
        roles = {"human": "user", "gpt": "assistant"}
        return [{"role": roles.get(m["from"], m["from"]), "content": m["value"]} for m in row["conversations"]]
    prompt = row.get("instruction") or row.get("prompt") or row.get("text") or ""
    if row.get("input"):
        prompt += "\n" + row["input"]
    turns = [{"role": "user", "content": prompt}]
    if row.get("output") is not None:
        turns.append({"role": "assistant", "content": row["output"]})
    return turns


@dataclass
class Sequence:
    ids: list[int]
    labels: list[int]
    segments: list[int]
    preview: list
    vision: dict | None = None

    def batch(self, device, dtype):
        args = {"input_ids": torch.tensor([self.ids], device=device),
                "labels": torch.tensor([self.labels], device=device)}
        if self.vision:
            args.update({k: v.to(device) for k, v in self.vision.items()})
        if len(self.segments) > 1:
            lengths = torch.tensor(self.segments)
            blocks = torch.arange(len(lengths)).repeat_interleave(lengths)
            allowed = (blocks[:, None] == blocks[None, :]).tril()
            mask = torch.zeros(allowed.shape, dtype=dtype).masked_fill_(~allowed, torch.finfo(dtype).min)
            args["attention_mask"] = mask[None, None].to(device)
            args["position_ids"] = torch.cat([torch.arange(n) for n in self.segments])[None].to(device)
        return args


def format_row(row, tokenizer, length, assistant=True, processor=None):
    vision = None
    if "text" in row and not any(k in row for k in ("messages", "conversations", "output", "prompt")):
        ids = tokenizer.encode(row["text"])[:length]
        labels = ids.copy()
    else:
        turns = messages(row)
        if row.get("image"):
            if processor is None:
                raise ValueError("Enable Vision model to format image data.")
            from PIL import Image
            with Image.open(row["image"]) as source:
                picture = source.convert("RGB")
            turns = [dict(t, content=[{"type": "text", "text": t["content"]}]) for t in turns]
            next(t for t in turns if t["role"] == "user")["content"].insert(0, {"type": "image"})

            def render(chat, generate=False):
                prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=generate)
                return processor(images=picture, text=prompt, return_tensors="pt")
            batch = render(turns)
            ids = batch["input_ids"][0].tolist()
            if len(ids) > length:
                raise ValueError("Increase sequence length to fit image tokens.")
            vision = {k:v for k,v in batch.items() if k != "input_ids"}
            def encode(chat, generate=False):
                return render(chat, generate)["input_ids"][0].tolist()
        else:
            def encode(chat, generate=False):
                return tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=generate, return_dict=False)
            ids = encode(turns)[:length]
        labels = ids.copy()
        if assistant:
            labels = [-100] * len(ids)
            for i, turn in enumerate(turns):
                if turn["role"] != "assistant" or not i:
                    continue
                prefix = encode(turns[:i], True)
                end = encode(turns[:i+1])
                if ids[:len(prefix)] != prefix[:len(ids)] or ids[:len(end)] != end[:len(ids)]:
                    raise ValueError("Chat template changes earlier tokens. Cannot mask safely.")
                labels[len(prefix):len(end)] = ids[len(prefix):len(end)]
    if not any(t != -100 for t in labels[1:]):
        raise ValueError("No supervised tokens after truncation. Check messages or increase sequence length.")
    labels[0] = -100
    preview = [(tokenizer.decode([token for token, _ in group]), active)
               for active, group in groupby(zip(ids, labels), lambda pair: pair[1] != -100)]
    return Sequence(ids, labels, [len(ids)], preview, vision)


def pack(rows, limit):
    bins = []
    for row in sorted(rows, key=lambda x: -len(x.ids)):
        if len(row.ids) > limit or row.vision:
            raise ValueError("Packing requires text sequences no longer than the bin.")
        target = next((b for b in bins if len(b.ids) + len(row.ids) <= limit), None)
        if target is None:
            target = Sequence([], [], [], [])
            bins.append(target)
        target.ids.extend(row.ids)
        target.labels.extend(row.labels)
        target.segments.extend(row.segments)
        target.preview.extend(row.preview)
    return bins


def score(model, sequence, average):
    batch = sequence.batch(model.device, model.dtype)
    labels = batch.pop("labels")[:, 1:]
    logits = model(**batch, use_cache=False).logits[:, :-1].float()
    return -F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="mean" if average else "sum")


def preference_loss(model, pair, objective, beta):
    chosen, rejected = (score(model, row, objective != "DPO") for row in pair)
    if objective == "SimPO":
        return -F.logsigmoid(beta * (chosen - rejected) - .5)
    if objective == "ORPO":
        def odds(value):
            return value - torch.log(-torch.expm1(value.clamp_max(-1e-7)))
        return -chosen - beta * F.logsigmoid(odds(chosen) - odds(rejected))
    from latentflow.models.common.lora import lora_disabled
    with torch.no_grad(), lora_disabled(model):
        reference = score(model, pair[0], False) - score(model, pair[1], False)
    return -F.logsigmoid(beta * (chosen - rejected - reference))


def train(model, rows, params, emit, stop, stages, kind, optimizer_config):
    from latentflow.engine.optimizers import build_optimizer
    from latentflow.training.diagnostics import BlockGradients
    parameters = list(model.parameters())
    if kind == "llm_ppo":
        from latentflow.training.language_ppo import PolicyUpdate
        policy = PolicyUpdate(model, params)
        parameters.extend(policy.critic.parameters())
    optimizer, label = build_optimizer(parameters, {"optimizer_type": "AdamW", "learning_rate": params["lr"],
                                                          **optimizer_config})
    blocks = BlockGradients(model) if optimizer_config.get("track_block_grads") else None
    from latentflow.training.language_objectives import grpo, kto, supervised
    model.train(kind == "llm_sft_loss")
    alpha = params.get("neftune", 0)
    def perturb(module, inputs, output):
        return output + torch.empty_like(output).uniform_(-1, 1) * (alpha / math.sqrt(output.shape[-2] * output.shape[-1]))
    handle = model.get_input_embeddings().register_forward_hook(perturb) if alpha else None
    losses = []
    try:
        for i in range(params["steps"]):
            if stop():
                raise InterruptedError("Training stopped")
            started = time.perf_counter()
            stages.enter("language_forward", i+1)
            index = (i // params["epochs"] if kind == "llm_ppo" else i) % len(rows)
            row = rows[index]
            optimizer.zero_grad(set_to_none=True)
            if kind == "llm_reward_model":
                loss = model(row)
            elif kind == "llm_ppo":
                if i % params["epochs"] == 0:
                    policy.sample(row)
                loss = policy.loss()
            elif kind == "llm_grpo":
                loss = grpo(model, params["tokenizer"], row, params, stop)
            elif params.get("objective") == "KTO":
                if len(rows) < 2:
                    raise ValueError("KTO requires at least two preference pairs")
                loss = kto(model, row, rows[(i+1) % len(rows)], params["beta"])
            elif "objective" in params:
                loss = preference_loss(model, row, params["objective"], params["beta"])
            else:
                loss = supervised(model, row, params)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite language model loss")
            stages.enter(kind, i+1)
            loss.backward()
            gradients = blocks.measure(optimizer) if blocks else None
            stages.enter("language_optimizer", i+1)
            grad_norm = (optimizer.gradient_norm() if getattr(optimizer, "fused_backward", False) else
                         torch.nn.utils.clip_grad_norm_(parameters, optimizer_config.get("grad_clip", 1) or float("inf"),
                                                       error_if_nonfinite=True).item())
            optimizer.step()
            losses.append(loss.item())
            emit(i+1, losses[-1], float(grad_norm), optimizer.param_groups[0]["lr"], label,
                 (time.perf_counter()-started)*1000, gradients, index, stages.drain())
    finally:
        if handle:
            handle.remove()
        model.eval()
    return losses
