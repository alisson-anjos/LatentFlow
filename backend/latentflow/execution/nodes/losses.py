"""Auxiliary losses run on their own ("Run Up To" a loss node): real networks on the connected tensors."""

from __future__ import annotations

from typing import Any

from latentflow.core.types import GraphNode
from latentflow.execution.core import ExecutionContext, NodeResult, executor, in_thread
from latentflow.training.aux_losses.base import StepView
from latentflow.training.aux_losses.stack import LOSS_NODES
from latentflow.training.backends import create_backend
from latentflow.core.arch_specs import resolve_dit_spec

_SIGMA = 0.5  # the noise level the Generative Backbone node predicts at


@executor("facial_pose_loss")
@executor("perceptual_loss")
async def auxiliary_loss(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    import torch

    prediction, target = inputs.get("prediction") or [], inputs.get("target_latent") or []
    if not prediction or not target:
        raise RuntimeError(f"{node.type}: connect the Model Pred of a Generative Backbone and the Target Latent of a VAE Encoder.")
    dit = next((n for n in ctx.plan.nodes_by_id.values() if n.type == "dit_model"), None)
    if dit is None:
        raise RuntimeError(f"{node.type}: the graph needs a Generative Backbone.")
    spec = resolve_dit_spec(str(dit.params.get("architecture", "")))
    backend = create_backend(spec["family"] if spec else "", dict(dit.params))
    loss = LOSS_NODES[node.type](node)

    def measure() -> float:
        backend.load_vae()
        loss.load(backend.device, backend.dtype)
        with torch.no_grad():
            clean = target[0].tensors["latent"].to(backend.device).float()
            guess, wanted = (prediction[0].tensors[k].to(backend.device).float() for k in ("latent", "target"))
            # x0 = x_sigma - sigma * v, written relative to the clean latent
            estimate = clean + _SIGMA * (wanted - guess)
            return float(loss.compare(StepView(1, 1, _SIGMA, estimate, clean, backend.decode_pixels)))

    try:
        value = await in_thread(measure)
    finally:
        backend.vae = None
        loss.model = loss.mesh = loss.detector = loss.blendshapes = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return NodeResult(values={"loss": {"node": node.id, "value": value}}, label=loss.label, value=f"{value:.5f}",
                      details={"kind": "metric", "shape": f"{loss.label} at sigma {_SIGMA}: {value:.5f}"})
