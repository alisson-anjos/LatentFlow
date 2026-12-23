"""Explanations of node settings, of every choice in their lists and of ports, for the interface and the documentation.

Each module holds ``HELP = {node_type: {"params": {name: text}, "options": {name: {choice: text}}}}``. Texts fill
settings that have no description of their own; choices get ``option_help``. Choices that a training refuses are
found from the same checks the trainer runs, so the documentation cannot promise what does not work.
The texts of the inputs and outputs are in ``ports``.
"""

from __future__ import annotations

from latentflow.core.registry import NodeRegistry
from latentflow.core.types import GraphNode
from latentflow.nodes.help import architect, compute, control_flow, data, images, models, presets, training, workflows, world_models
from latentflow.nodes.help.ports import port_texts, with_texts

SOURCES = (data, images, models, architect, world_models, training, control_flow, compute, presets, workflows)
NOT_AVAILABLE = "Not available yet: "


def merged() -> dict[str, dict[str, dict]]:
    table: dict[str, dict[str, dict]] = {}
    for module in SOURCES:
        for node_type, entry in module.HELP.items():
            slot = table.setdefault(node_type, {"params": {}, "options": {}})
            slot["params"].update(entry.get("params", {}))
            slot["options"].update(entry.get("options", {}))
        for node_type, texts in getattr(module, "LIST_SETTINGS", {}).items():
            table.setdefault(node_type, {"params": {}, "options": {}})["params"].update(texts)
    table["checkpoint_grid"] = table["sample_generator"]
    return table


def refused(node_type: str, name: str, choice: str) -> str | None:
    """What a training says about this choice when nothing else in the workflow is unusual."""
    from latentflow.training.config import unsupported_settings

    found = unsupported_settings([GraphNode(id="n", type=node_type, params={name: choice})])
    return found[0] if found else None


def apply_help() -> None:
    table = merged()
    ports = port_texts()
    for spec in NodeRegistry.list_specs():
        texts = ports.get(spec.type, {})
        spec.inputs = with_texts(spec.inputs, texts.get("inputs", {}))
        spec.outputs = with_texts(spec.outputs, texts.get("outputs", {}))
        entry = table.get(spec.type, {"params": {}, "options": {}})
        for param in spec.params:
            if not param.description and param.name in entry["params"]:
                param.description = entry["params"][param.name]
            if param.options:
                texts = dict(entry["options"].get(param.name, {}))
                for choice in param.options:
                    reason = refused(spec.type, param.name, choice)
                    if reason and not texts.get(choice, "").startswith(NOT_AVAILABLE):
                        texts[choice] = f"{NOT_AVAILABLE}training refuses {reason}." + (f" {texts[choice]}" if texts.get(choice) else "")
                param.option_help = {c: texts[c] for c in param.options if c in texts} or None
