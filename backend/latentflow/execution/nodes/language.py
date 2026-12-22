"""Language nodes run as standalone graphs, like the Model Architect."""
from __future__ import annotations

import asyncio
import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

from latentflow.core.registry import NodeRegistry
from latentflow.execution.core import NodeResult, executor, in_thread
from latentflow.training.language import format_row, load_rows, messages, pack, score, train


@dataclass
class LanguageModel:
    path: str
    settings: dict
    tokenizer: object
    processor: object = None
    adapter: Path | None = None

    def load(self, training=False):
        import re
        from latentflow.models.common.lora import inject_lora, load_lora
        from latentflow.vlm.features import frozen_language_model
        p = self.settings
        net = frozen_language_model(self.path, p["vision"], p["precision"])
        if training or self.adapter:
            targets = []
            for name, layer in net.named_modules():
                if not isinstance(layer, torch.nn.Linear) or layer is net.get_output_embeddings():
                    continue
                group = ("projector" if "projector" in name or "merger" in name else
                         "vision" if "vision" in name or "visual" in name else "language")
                if not p[f"freeze_{group}"]:
                    targets.append(re.escape(name))
            if not targets:
                raise ValueError("No eligible linear layers. Check the model and frozen groups.")
            inject_lora(net, targets, p["rank"], 2 * p["rank"])
            if self.adapter:
                load_lora(net, self.adapter / "adapter_model.safetensors")
        return net.eval()


def _output(ctx, prefix):
    root = ctx.workspace / "models"
    root.mkdir(exist_ok=True, parents=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def _generate(net, tokenizer, prompt, count):
    encoded = tokenizer(prompt, return_tensors="pt").to(net.device)
    output = net.generate(**encoded, max_new_tokens=count, do_sample=False)
    return tokenizer.decode(output[0, encoded.input_ids.shape[1]:], skip_special_tokens=True)


def _gguf(model, ctx, quant):
    import sys
    converter = shutil.which("convert_hf_to_gguf.py") or shutil.which("convert-hf-to-gguf")
    binary = shutil.which("llama-quantize")
    if not converter or not binary:
        raise RuntimeError("Install llama.cpp with convert_hf_to_gguf.py and llama-quantize on PATH.")
    if model.settings["vision"] or model.settings["precision"] in {"NF4", "FP8"}:
        raise ValueError("Export requires an unquantized text model.")
    folder = _output(ctx, "gguf-")
    target = folder / f"model-{quant}.gguf"
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = model.path
        if model.adapter or not Path(path).is_dir():
            net = model.load()
            if model.adapter:
                from latentflow.models.common.adapters import LoRALinear
                with torch.no_grad():
                    for name, layer in list(net.named_modules()):
                        if isinstance(layer, LoRALinear):
                            parent, _, key = name.rpartition(".")
                            layer.base.weight.add_(layer.delta_weight().to(layer.base.weight))
                            setattr(net.get_submodule(parent), key, layer.base)
            path = str(Path(temp) / "merged")
            net.save_pretrained(path)
            model.tokenizer.save_pretrained(path)
            del net
        base = str(Path(temp) / "base.gguf")
        command = [sys.executable, converter] if converter.endswith(".py") else [converter]
        subprocess.run([*command, path, "--outfile", base, "--outtype", "f16"], check=True)
        subprocess.run([binary, base, str(target), quant], check=True)
    (folder / "Modelfile").write_text(f"FROM ./{target.name}\n", encoding="utf-8")
    return NodeResult(values={"file": target}, label="GGUF", value=str(target))


def _run(node, inputs, ctx, progress, loop):
    from dataclasses import replace
    kind = node.type
    spec = NodeRegistry.get(kind).get_spec()
    p = {param.name: node.params.get(param.name, param.default) for param in spec.params}
    model = inputs.get("model")
    data = inputs.get("data")
    def result(key, values):
        return NodeResult(values={key: values}, label=spec.title, value=str(len(values)))

    from latentflow.training import corpus, language_metrics

    def report(stats, title, value):
        return NodeResult(values={"metrics": stats}, label=title, value=value,
                          details={"kind": "text", "text": json.dumps(stats, ensure_ascii=False, indent=2)})

    if kind == "llm_corpus":
        split = corpus.split(data, **p)
        return NodeResult(values={"data": split.train, "validation": split.validation},
                          label=spec.title, value=f"{len(split.train)} / {len(split.validation)}")
    if kind in {"llm_tokenizer", "llm_token_cache"}:
        docs = [row["text"] for row in data]
        if not docs or not all(isinstance(d, str) and d.strip() for d in docs):
            raise ValueError("Provide non-empty text records")
        if kind == "llm_tokenizer":
            tok = corpus.fit(docs, p["vocab"])
            path = _output(ctx, "tokenizer-") / "tokenizer.json"
            tok.save(str(path))
            return NodeResult(values={"tokenizer": tok}, label=spec.title, value=str(tok.get_vocab_size()),
                              details={"path": str(path)})
        windows = corpus.cache(docs, inputs["tokenizer"], p["length"], ctx.workspace / "cache" / "tokens", ctx.should_stop)
        return NodeResult(values={"tokens": windows}, label=spec.title, value=f"{len(windows.ids)} tokens",
                          details={"reused": windows.reused, "windows": len(windows)})
    if kind == "llm_tokenizer_inspector":
        tok = inputs["tokenizer"]
        encoded = tok.encode(p["prompt"])
        stats = dict(ids=encoded.ids, pieces=encoded.tokens, decoded=tok.decode(encoded.ids, skip_special_tokens=False),
                     bytes_per_token=len(p["prompt"].encode()) / max(1, len(encoded.ids)))
        return report(stats, spec.title, f"{len(encoded.ids)} tokens")
    if kind == "metrics_compare":
        a, b = inputs["a"], inputs["b"]
        delta = language_metrics.compare(a, b)
        return NodeResult(values={"metrics": delta}, label="B − A", value=str(delta),
                          details={"kind": "text", "text": "\n".join(
                              f"{k}: {a[k]:.6g} → {b[k]:.6g} ({v:+.6g})" for k, v in delta.items())})
    if kind == "llm_benchmark":
        stats = language_metrics.benchmark(model, data[:p["limit"]], ctx.should_stop)
        return report(stats, spec.title, f"{stats['accuracy']:.1%}")
    if kind == "llm_evaluator" and isinstance(inputs["tokens"], corpus.Windows):
        stats = language_metrics.evaluate_windows(model, inputs["tokens"], p["prompt"], p["new_tokens"], ctx.should_stop)
        return report(stats, "PPL", f"{stats['perplexity']:.4g}")

    if kind == "llm_dataset_loader":
        return result("data", load_rows(p["path"], ctx.resolve_path, p["limit"]))
    if kind == "llm_model":
        from latentflow.vlm.features import language_processor
        if not p["path"].strip():
            raise ValueError("Provide a model folder or Hugging Face model ID.")
        path = str(ctx.resolve_path(p["path"]))
        tokenizer, processor = language_processor(path, p["vision"])
        return NodeResult(values={"model": LanguageModel(path, p, tokenizer, processor)}, label=spec.title, value=path)
    if kind == "llm_chat_formatter":
        rows = [format_row(row, model.tokenizer, p["length"], p["assistant"], model.processor) for row in data]
        return result("tokens", rows)
    if kind == "llm_sequence_packer":
        return result("tokens", pack(inputs["tokens"], p["length"]))
    if kind == "llm_preference_formatter":
        def answer(row, key):
            turns = row[key]
            if isinstance(turns, str):
                turns = messages(row) + [{"role": "assistant", "content": turns}]
            return format_row({"messages": turns}, model.tokenizer, p["length"])
        return result("pairs", [(answer(row, "chosen"), answer(row, "rejected")) for row in data])
    if kind == "llm_reward_verifier":
        from latentflow.training.language_objectives import verify
        rewards = [int(verify(str(r.get("output", r.get("text", ""))), r, p)) for r in data]
        return NodeResult(values={"reward": rewards, "data": [r for r,v in zip(data, rewards) if v]},
                          label=spec.title, value=f"{sum(rewards)}/{len(data)}")
    if kind == "model_export_gguf":
        return _gguf(model, ctx, p["quant"])
    if kind == "llm_synthetic_generator":
        net = model.load()
        rows = []
        for i, row in enumerate(data):
            if ctx.should_stop():
                raise InterruptedError("Generation stopped")
            turns = messages(row)
            prompt = model.tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
            generated = _generate(net, model.tokenizer, prompt, p["new_tokens"])
            rows.append({**row, "messages": [*turns, {"role":"assistant", "content":generated}], "output":generated})
            progress(i+1, len(data))
        return result("data", rows)
    if kind == "llm_evaluator":
        net = model.load()
        rows = inputs["tokens"]
        with torch.no_grad():
            nll = -sum(score(net, row, False).item() for row in rows)
            total = sum(sum(t != -100 for t in row.labels) for row in rows)
            ppl = math.exp(nll / total)
            sample = _generate(net, model.tokenizer, p["prompt"], p["new_tokens"]) if p["prompt"] else ""
        return NodeResult(values={"metrics": {"perplexity": ppl, "sample":sample}}, label="PPL",
                          value=f"{ppl:.4g}", details={"kind":"text", "text": sample})
    rows = inputs.get("tokens") or inputs.get("pairs")
    if kind == "llm_ppo":
        if model.settings["vision"] or inputs["reward"].backbone != model.path:
            raise ValueError("Use the reward head with the same text backbone")
        p["reward"] = inputs["reward"]
    if kind in {"llm_grpo", "llm_ppo"}:
        p["tokenizer"] = model.tokenizer
        rows = data
    if not rows:
        raise ValueError("Empty training set")
    from latentflow.training.stages import StageReporter
    from latentflow.training.telemetry import gpu_state
    stages = StageReporter(loop, ctx.plan, None, ctx.emit)
    stages.nodes[kind] = node.id
    origins = {e.target_handle: e.source for e in ctx.plan.edges if e.target == node.id}
    stages.nodes["language_optimizer"] = origins.get("optimizer", node.id)
    stages.nodes["language_forward"] = origins.get("model", node.id)
    stages.enter("language_forward")
    from latentflow.training.language_ppo import PairwiseReward, RewardHead
    net = PairwiseReward(model) if kind == "llm_reward_model" else model.load(training=True)
    engine = "Reward" if kind == "llm_reward_model" else "LoRA"
    stages.drain()
    gpu = {}
    def emit(step, loss, norm, lr, optimizer, ms, gradients, index, times):
        if step == 1 or step % 25 == 0:
            gpu.update(gpu_state())
        cards = {key: {"primary_label": "ms", "primary_value": f"{duration:.1f}", "chart_value": duration,
                       "step_ms": duration} for key, duration in times.items()}
        cards[node.id].update(primary_label="Loss", primary_value=f"{loss:.5f}", chart_value=loss)
        event = dict(type="step_metrics", step=step, max_steps=p["steps"], loss=loss, grad_norm=norm,
                     lr=lr, psnr=0, step_ms=ms, block_grads=gradients, per_node=cards,
                     vram_mb=torch.cuda.memory_allocated() // 2**20 if torch.cuda.is_available() else 0,
                     backend_engine=f"{engine} · {optimizer}", sample_name=f"#{index+1}", sample_path="",
                     loss_breakdown={"total":dict(label=spec.title, color=spec.accent, raw=loss, weight=1., weighted=loss)}, **gpu)
        asyncio.run_coroutine_threadsafe(ctx.emit(event), loop).result()
    losses = train(net, rows, p, emit, ctx.should_stop, stages, kind, inputs.get("optimizer") or {})
    stages.enter(kind, len(losses))
    if kind == "llm_reward_model":
        from safetensors.torch import save_file
        head = RewardHead(model.path, net.head.weight.detach().cpu())
        path = _output(ctx, "reward-") / "reward.safetensors"
        save_file({"weight": head.weight}, str(path), metadata={"backbone": head.backbone})
        return NodeResult(values={"reward": head, "metrics": {"loss": losses[-1]}}, label=spec.title,
                          value=f"{losses[-1]:.5g}", details={"path": str(path)})
    folder = _output(ctx, "adapter-")
    from latentflow.models.common.lora import save_lora
    save_lora(net, folder / "adapter_model.safetensors", {"base_model": model.path, "settings": json.dumps(model.settings)})
    (model.processor or model.tokenizer).save_pretrained(folder)
    return NodeResult(values={"model":replace(model, adapter=folder), "metrics":{"loss":losses[-1]}},
                      label=spec.title, value=f"{losses[-1]:.5g}", details={"path":str(folder), "loss":losses[-1]})


async def run_language(node, inputs, ctx):
    result = await in_thread(_run, node, inputs, ctx, ctx.thread_progress(node.id), asyncio.get_running_loop())
    if "path" in result.details:
        await ctx.log("info", f"[{node.type}] {result.details['path']}")
    return result


for name in ("llm_corpus", "llm_tokenizer", "llm_tokenizer_inspector", "llm_token_cache",
             "llm_benchmark", "metrics_compare", "llm_reward_model", "llm_ppo", "llm_dataset_loader", "llm_model", "llm_chat_formatter", "llm_sequence_packer",
             "llm_preference_formatter", "llm_synthetic_generator", "llm_sft_loss", "llm_evaluator",
             "llm_alignment_objective", "llm_grpo", "llm_reward_verifier", "model_export_gguf"):
    executor(name)(run_language)
