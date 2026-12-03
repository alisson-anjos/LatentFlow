"""Image similarity metrics that need no model weights (PSNR, SSIM, sharpness)."""

from __future__ import annotations

from typing import Any

from latentflow.core.types import GraphNode
from latentflow.engine.image_quality import psnr, ssim
from latentflow.engine.data_pipeline import sharpness
from latentflow.execution.core import ExecutionContext, NodeResult, executor, in_thread, stream

_NEEDS_WEIGHTS = ("compute_lpips", "compute_dinov3_cosine", "compute_color_delta_e")


def _measure(reference: list, generated: list) -> list[dict[str, float]]:
    rows = []
    for ref, gen in zip(reference, generated):
        a, _ = ref.render()
        b, _ = gen.render()
        b = b.resize(a.size)
        rows.append({"file": gen.path.name, "psnr": psnr(a, b), "ssim": ssim(a, b), "sharpness": sharpness(b)})
    return rows


@executor("image_metrics")
async def image_metrics(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    reference, generated = stream(inputs.get("reference")), stream(inputs.get("generated"))
    if not reference or not generated:
        raise RuntimeError("image_metrics: connect both 'reference' and 'generated' image streams.")
    skipped = [name.removeprefix("compute_") for name in _NEEDS_WEIGHTS if node.params.get(name)]
    if skipped:
        await ctx.log("warn", f"[Metrics] not implemented yet, so not reported: {', '.join(skipped)}")
    rows = await in_thread(_measure, reference, generated)
    mean = {k: sum(r[k] for r in rows) / len(rows) for k in ("psnr", "ssim", "sharpness")}
    summary = {"pairs": len(rows), **mean, "not_computed": skipped}
    return NodeResult(values={"metrics": summary, "loss": 1.0 - mean["ssim"]}, label="PSNR / SSIM",
                      value=f"{mean['psnr']:.1f}dB · {mean['ssim']:.3f}", details={"kind": "json", **summary, "rows": rows[:50]})
