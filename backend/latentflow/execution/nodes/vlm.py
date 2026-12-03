"""VLM nodes: captioning and quality scoring of dataset files."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from latentflow.core.types import GraphNode
from latentflow.engine.data_pipeline import Item
from latentflow.execution.core import ExecutionContext, NodeResult, executor, in_thread, stream
from latentflow.vlm import NATIVE, SCORING_REQUEST, VlmAnswer, open_session, parse_score

MAX_INITIAL_FAILURES = 3
ROLES = ("auto_captioner", "dataset_curator")


async def _ask_each(node: GraphNode, ctx: ExecutionContext, items: list[Item], instruction: str, prefix: str,
                    accept) -> tuple[list[Item], str | None, str]:
    """Question every file; ``accept(item, answer)`` returns the new item and a log line, or None and why not."""
    session = await in_thread(open_session, node)
    kept: list[Item] = []
    preview, last_error = None, ""
    try:
        for index, item in enumerate(items, start=1):
            if ctx.should_stop():
                break
            answer: VlmAnswer = await in_thread(session.ask, item.path, instruction, prefix)
            preview = answer.preview or preview
            await ctx.progress(node.id, index, len(items), answer.preview)
            updated, note = (None, answer.error) if answer.error else accept(item, answer.text)
            if updated is None:
                last_error = note
                await ctx.log("warn", f"[VLM] [{index}/{len(items)}] {item.path.name}: {note}")
                if not kept and index >= MAX_INITIAL_FAILURES:
                    break
                continue
            kept.append(updated)
            await ctx.log("info", f"[VLM] [{index}/{len(items)}] {item.path.name} -> {note}")
    finally:
        await in_thread(session.close)
    if not kept:
        hint = "" if str(node.params.get("provider", NATIVE)) in (NATIVE, "local_transformers") else " Check that your VLM server is running and set 'Endpoint URL' on the node."
        raise RuntimeError(f"VLM: no file could be processed.{hint} Last error: {last_error}")
    return kept, preview, last_error


def _scoring(rubric: str) -> str:
    return f"{rubric}\n\n{SCORING_REQUEST}"


def _accept_score(item: Item, text: str):
    found = parse_score(text)
    return (None, f"no score in the reply: {text[:80]}") if found is None else (replace(item, score=found), f"{found:g}/10")


@executor("vlm_critic")
async def vlm_critic(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    role = str(node.params.get("role", "auto_captioner"))
    if role == "rl_reward_judge":  # it scores the samples the trainer generates, not dataset files
        return NodeResult(values={"reward": {}}, label="Reward judge", value=f"every {node.params.get('eval_every', 5)} steps",
                          details={"kind": "config", "provider": node.params.get("provider"), "model": node.params.get("model_name")})
    if role not in ROLES:
        raise RuntimeError(f"vlm_critic: role '{role}' is not implemented yet; available: {', '.join(ROLES)}.")
    items = stream(inputs.get("media")) or stream(inputs.get("text"))
    if not items:
        raise RuntimeError("vlm_critic: no images or videos to look at.")
    rubric = str(node.params.get("rubric", "") or "").strip()
    prefix = str(node.params.get("trigger_prefix", "") or "").strip()

    if role == "auto_captioner":
        instruction = rubric or "Write a detailed training caption for this file. Output only the caption."
        kept, preview, _ = await _ask_each(node, ctx, items, instruction, prefix,
                                           lambda item, text: (replace(item, caption=text), text[:110]))
        # Without an export node, captions are written next to the source files.
        if not any(n.type == "save_to_disk" for n in ctx.plan.nodes_by_id.values()):
            for item in kept:
                item.path.with_suffix(".txt").write_text(item.caption + "\n", encoding="utf-8")
        label, value = "Captioned", f"{len(kept)}/{len(items)}"
        # a connected score output asks for a second judgement of every captioned file
        if any(e.source == node.id and e.source_handle == "reward" for e in ctx.plan.edges):
            kept, preview, _ = await _ask_each(node, ctx, kept, _scoring("Rate the visual quality of this training sample."),
                                               "", _accept_score)
    else:
        kept, preview, _ = await _ask_each(node, ctx, items, _scoring(rubric or "Rate the quality of this training sample."),
                                           "", _accept_score)
        mean = sum(i.score for i in kept) / len(kept)
        label, value = "Mean score", f"{mean:.2f} ({len(kept)}/{len(items)} scored)"
    scores = {str(i.path): i.score for i in kept if i.score is not None}
    return NodeResult(values={"text": kept, "media": kept, "reward": scores}, label=label, value=value, preview=preview)
