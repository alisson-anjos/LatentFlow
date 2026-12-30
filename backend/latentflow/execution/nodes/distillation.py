"""Running the few-step distillation nodes on their own: what they would hand to the training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from latentflow.core.types import GraphNode
from latentflow.engine.data_pipeline import Item
from latentflow.execution.core import Encoded, ExecutionContext, NodeResult, executor, in_thread
from latentflow.training.dmd2.inputs import read_embeddings, read_prompts
from latentflow.training.dmd2.settings import Dmd2Settings, parse_clips


@executor("prompt_set")
async def prompt_set(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    prompts = await in_thread(read_prompts, node.params, ctx.resolve_path)
    items = [Item(path=Path(f"{p.name}.txt"), caption=p.text) for p in prompts]
    return NodeResult(values={"text": items}, label="Prompts", value=str(len(prompts)),
                      details={"kind": "text", "total": len(prompts), "text": "\n".join(p.text for p in prompts[:20])})


@executor("text_embeddings")
async def text_embeddings(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    prompts = await in_thread(read_embeddings, node.params, ctx.resolve_path)
    encoded = [Encoded(Item(path=Path(f"{p.name}.safetensors"), caption=p.text), p.conditioning) for p in prompts]
    lengths = [p.conditioning["embeds"].shape[0] for p in prompts]
    shape = f"{len(prompts)} × [{min(lengths)}–{max(lengths)}, {prompts[0].conditioning['embeds'].shape[1]}]"
    return NodeResult(values={"conditioning": encoded}, label="Encoded prompts", value=str(len(prompts)),
                      details={"kind": "tensor", "shape": shape, "stats": prompts[0].text[:200]})


@executor("noise_clips")
async def noise_clips(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    clips = parse_clips(node.params.get("clips") or "")
    return NodeResult(values={"latent": []}, label="Clips", value=str(len(clips)),
                      details={"kind": "json", "clips": [f"{clip} x{clip.weight:g}" for clip in clips]})


@executor("dmd2_distillation")
async def dmd2_distillation(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    settings = Dmd2Settings.of(node.params)
    return NodeResult(values={"loss": None}, label="DMD2", value=f"{'/'.join(map(str, settings.steps))} steps")
