"""Fixed-noise validation and base-model preservation for flow training."""
import torch
from torch.nn.functional import mse_loss

from latentflow.models.common.lora import lora_disabled


def connected(plan, kind):
    nodes = [node for node in plan.nodes_by_id.values() if node.type == kind and any(
        edge.target == node.id and edge.target_handle == "metrics"
        and plan.nodes_by_id[edge.source].type == "trainer_engine" for edge in plan.edges)]
    if len(nodes) > 1:
        raise ValueError(f"Only one {kind} can monitor a trainer.")
    return nodes[0] if nodes else None


@torch.no_grad()
def base_prediction(backend, args, kwargs):
    # Keep the audio noise draw identical in the two forwards.
    with torch.random.fork_rng(), lora_disabled(backend.transformer):
        return backend.predict(*args, **kwargs).float().detach()


@torch.no_grad()
def evaluate(backend, samples, device):
    model = backend.transformer
    training = model.training
    losses = []
    try:
        model.eval()
        with torch.random.fork_rng():
            torch.manual_seed(1729)
            for latent, cond, refs in samples:
                clean = latent.to(device).float()
                noise = torch.randn_like(clean)
                sigma = torch.tensor([.5], device=device)
                kwargs = {"references": refs} if refs else {}
                pred = backend.predict(((clean + noise) * .5).to(backend.dtype), sigma, cond, **kwargs)
                losses.append(mse_loss(pred.float(), noise - clean))
        value = torch.stack(losses).mean()
        if not torch.isfinite(value):
            raise RuntimeError("Non-finite validation loss")
        return value.item()
    finally:
        model.train(training)
