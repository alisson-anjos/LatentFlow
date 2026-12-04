"""Model tool nodes: the source and the operation only describe the work, Save Model carries it out."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from latentflow.core.types import GraphNode
from latentflow.engine.model_tools import ExtractSettings, ModelSource, convert_model, extract_lora, merge_lora, model_source, resize_lora
from latentflow.engine.model_tools.hf_compressed import TARGETS, scheme_for
from latentflow.execution.core import ExecutionContext, NodeResult, executor, in_thread


def _existing(ctx: ExecutionContext, raw: str, who: str) -> Path:
    path = ctx.resolve_path(raw.strip()) if raw.strip() else None
    if path is None or not path.is_file():
        raise RuntimeError(f"{who}: choose an existing .safetensors file (got '{raw}').")
    return path


@executor("model_file")
async def model_file(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    # a lone file stays a path (every model tool takes it); a folder or a repository becomes a sharded source
    source = await in_thread(model_source, str(node.params.get("path", "")), ctx.resolve_path)
    size = f"{source.size / 1024**3:.2f} GB"
    if not source.sharded:
        path = source.shards[0]
        return NodeResult(values={"file": path}, label=path.name, value=size, details={"path": str(path)})
    return NodeResult(values={"file": source}, label=source.label, value=f"{size} · {len(source.shards)} shards",
                      details={"path": str(source.folder), "shards": len(source.shards)})


def _single(value: Any, who: str) -> Any:
    if isinstance(value, ModelSource):
        raise RuntimeError(f"{who}: this tool takes one .safetensors file; sharded models can be converted only.")
    return value


@executor("model_quantize")
async def model_quantize(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    source = inputs.get("file")
    if not source:
        raise RuntimeError("Quantize / Convert Model: connect a Model File.")
    plan = {"kind": "convert", "source": source, "node": node.id, "format": str(node.params.get("format")),
            "skip": str(node.params.get("skip_layers", "")), "target": str(node.params.get("target") or TARGETS[0])}
    if plan["target"] != TARGETS[0]:
        scheme_for(plan["format"])  # refuse a format the target has no layout for before anything runs
    return NodeResult(values={"result": plan}, label="Convert", value=plan["format"], details={"kind": "config"})


@executor("lora_extract")
async def lora_extract(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    base, tuned = inputs.get("base"), inputs.get("tuned")
    if not base or not tuned:
        raise RuntimeError("Extract LoRA: connect the base model and the tuned model.")
    base, tuned = _single(base, "Extract LoRA"), _single(tuned, "Extract LoRA")
    settings = ExtractSettings(str(node.params.get("method", "fixed rank")), int(node.params.get("rank", 32)),
                               float(node.params.get("threshold", 0.9)), float(node.params.get("minimum_change", 1e-4)))
    plan = {"kind": "extract", "base": base, "tuned": tuned, "node": node.id, "settings": settings}
    return NodeResult(values={"result": plan}, label="Extract", value=f"{settings.method}, rank {settings.rank}", details={"kind": "config"})


@executor("lora_merge")
async def lora_merge(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    base, lora = inputs.get("base"), inputs.get("lora")
    if not base or not lora:
        raise RuntimeError("Merge LoRA: connect the base model and the LoRA.")
    base, lora = _single(base, "Merge LoRA"), _single(lora, "Merge LoRA")
    plan = {"kind": "merge", "base": base, "lora": lora, "node": node.id, "strength": float(node.params.get("strength", 1.0))}
    return NodeResult(values={"result": plan}, label="Merge", value=f"strength {plan['strength']:g}", details={"kind": "config"})


@executor("lora_resize")
async def lora_resize(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    lora = inputs.get("lora")
    if not lora:
        raise RuntimeError("Resize LoRA: connect a LoRA file.")
    settings = ExtractSettings(str(node.params.get("method", "frobenius norm kept")), int(node.params.get("rank", 32)),
                               float(node.params.get("threshold", 0.95)))
    plan = {"kind": "resize", "lora": lora, "node": node.id, "settings": settings}
    return NodeResult(values={"result": plan}, label="Resize", value=f"{settings.method}, rank {settings.rank}", details={"kind": "config"})


@executor("model_save")
async def model_save(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    plan = inputs.get("model")
    if not isinstance(plan, dict):
        raise RuntimeError("Save Model: connect a Quantize / Convert, Extract LoRA, Merge LoRA or Resize LoRA node.")
    raw = str(node.params.get("output_path", "")).strip()
    sharded = plan["kind"] == "convert" and isinstance(plan["source"], ModelSource) and plan["source"].sharded
    if sharded and raw.endswith(".safetensors"):
        raw = raw.removesuffix(".safetensors")  # a sharded model is written as a folder of shards
    if not raw or (not sharded and not raw.endswith(".safetensors")):
        raise RuntimeError("Save Model: the output file must end in .safetensors.")
    target = Path(raw).expanduser()
    if not target.is_absolute():
        target = ctx.workspace.parent / target
    if target.exists() and (not target.is_dir() or any(target.iterdir())) and not node.params.get("overwrite"):
        raise RuntimeError(f"Save Model: {target.name} already exists; change the name or allow overwriting.")
    loop = asyncio.get_running_loop()

    def progress(done: int, total: int) -> None:
        if done % max(1, total // 40) == 0 or done == total:
            asyncio.run_coroutine_threadsafe(ctx.progress(plan["node"], done, total), loop)

    if plan["kind"] == "convert":
        source = plan["source"] if isinstance(plan["source"], ModelSource) else ModelSource((plan["source"],), None, plan["source"].name)
        result = await in_thread(convert_model, source, target, plan["format"], plan["skip"], None, progress,
                                 plan.get("target", TARGETS[0]))
        summary = (f"{result.converted} converted, {result.kept} kept | {result.bytes_before / 1024**3:.2f} -> "
                   f"{result.bytes_after / 1024**3:.2f} GB | mean weight error {result.mean_error:.2%}")
    elif plan["kind"] == "merge":
        result = await in_thread(merge_lora, plan["base"], plan["lora"], target, plan["strength"], None, progress)
        summary = f"{result.layers} layers merged at strength {plan['strength']:g}, {result.copied} tensors copied"
    elif plan["kind"] == "resize":
        result = await in_thread(resize_lora, plan["lora"], target, plan["settings"], None, progress)
        summary = (f"{result.layers} layers, mean rank {result.rank_before:.1f} -> {result.rank_after:.1f} | "
                   f"{result.kept_norm:.1%} of the LoRA kept")
    else:
        result = await in_thread(extract_lora, plan["base"], plan["tuned"], target, plan["settings"], None, progress)
        summary = (f"{result.layers} layers, mean rank {result.mean_rank:.1f}, {result.skipped} unchanged | "
                   f"{result.kept_norm:.1%} of the difference kept")
    await ctx.log("info", f"[Model Tools] {summary} -> {target}")
    return NodeResult(label="Saved", value=target.name, details={"summary": summary, "path": str(target)})
