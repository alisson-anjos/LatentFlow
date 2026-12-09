"""Single place that decides whether a graph may enter the training loop.

LatentFlow must never present a run as model training unless a backend that really
trains the selected model is registered (``ModelPluginSpec.training_ready``).
Otherwise the only way to execute a Trainer Engine graph is the explicitly opted-in
simulation mode, which exercises the graph and UI without producing any weights.
"""

from __future__ import annotations

from typing import Any, Iterable

from latentflow.models.plugin_registry import find_model_plugin, list_model_plugins
from latentflow.training.config import unsupported_nodes, unsupported_settings

SIMULATION_BACKEND_LABEL = "SIMULATION (no model is trained)"


def is_simulation(nodes: Iterable[Any]) -> bool:
    return any(
        n.type == "trainer_engine" and bool(n.params.get("simulation_mode", False)) for n in nodes
    )


def trainable_models() -> list[str]:
    return [p.arch_key for p in list_model_plugins() if p.training_ready]


def is_grounded_segmentation_graph(nodes: Iterable[Any]) -> bool:
    """A Trainer Engine with a Segmentation Model: trains the prompt adapter between frozen models."""
    types = {n.type for n in nodes}
    return "segmentation_model" in types and "trainer_engine" in types


def training_block_reason(nodes: Iterable[Any]) -> str | None:
    """Return why this graph cannot train, or None if it may run."""
    nodes = list(nodes)
    if not any(n.type == "trainer_engine" for n in nodes) or is_simulation(nodes):
        return None
    if is_grounded_segmentation_graph(nodes):
        return None  # its own training path (engine/grounded_segmentation_workflow.py)

    dit = next((n for n in nodes if n.type == "dit_model"), None)
    arch = str(dit.params.get("architecture", "MiniMax-H3-Image")) if dit else ""
    plugin = find_model_plugin(arch) if arch else None
    if plugin is not None and plugin.training_ready and plugin.trainer_hook is not None:
        refused = unsupported_nodes(nodes)
        if refused:
            return f"Real training does not support these nodes yet: {', '.join(refused)}. Remove or bypass them."
        ignored = unsupported_settings(nodes)
        if ignored:
            return f"Real training does not support yet: {'; '.join(ignored)}."
        return None

    subject = f"'{arch}'" if arch else "a graph without a Generative Backbone"
    return (
        f"Training is not implemented yet for {subject} (real training currently works for: {', '.join(trainable_models())}). No weights would be learned from your dataset. "
        "To exercise the graph and UI only, enable 'Simulation Mode' on the Trainer Engine node."
    )
