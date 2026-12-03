"""Changing settings of existing nodes, checked against what each node really offers."""

from __future__ import annotations

from typing import Any

from latentflow.core.registry import NodeRegistry


#: names models often use for a setting, mapped to the real one when the node has it
ALIASES = {"dataset_loader": {"source": "source_uri", "dataset_path": "source_uri", "path": "source_uri"}}


def real_names(node_type: str, params: dict[str, Any]) -> dict[str, Any]:
    known = ALIASES.get(node_type, {})
    return {known.get(name, name): value for name, value in params.items()}


def check_settings(spec: Any, node_id: str, params: dict[str, Any], present: dict[str, Any]) -> None:
    """Every setting must exist on the node (or already be in it) and selections must be among the options."""
    known = {p.name: p for p in spec.params} if spec else {}
    for name, value in params.items():
        if spec and name not in known and name not in present:
            raise RuntimeError(f"Node '{node_id}' ({spec.type}) has no setting '{name}'. It has: {', '.join(known)}.")
        options = known[name].options if name in known else None
        if options and value not in options:
            raise RuntimeError(f"'{value}' is not an option of {node_id}.{name}. Options: {', '.join(options)}.")


def apply_changes(graph: dict[str, Any], changes: dict[str, dict[str, Any]], remove: list[str]) -> dict[str, Any]:
    """A copy of ``graph`` with only the named settings changed and the named nodes (and their wires) removed."""
    nodes = {n["id"]: {**n, "params": dict(n.get("params") or {})} for n in graph["nodes"]}
    specs = {s.type: s for s in NodeRegistry.list_specs()}
    for key, params in (changes or {}).items():
        of_type = [i for i, n in nodes.items() if n["type"] == key]
        node_id = key if key in nodes else of_type[0] if len(of_type) == 1 else key  # a type names its only node
        if node_id not in nodes:
            raise RuntimeError(f"No node '{node_id}' here. Nodes: " + ", ".join(f"{i} ({n['type']})" for i, n in nodes.items()))
        params = real_names(nodes[node_id]["type"], params)
        check_settings(specs.get(nodes[node_id]["type"]), node_id, params, nodes[node_id]["params"])
        nodes[node_id]["params"].update(params)
    gone = set(remove or [])
    unknown = gone - set(nodes)
    if unknown:
        raise RuntimeError(f"Cannot remove unknown nodes: {', '.join(sorted(unknown))}.")
    return {**graph, "nodes": [n for i, n in nodes.items() if i not in gone],
            "edges": [e for e in graph["edges"] if e["source"] not in gone and e["target"] not in gone]}


def refuse_fake_training(nodes: list[dict[str, Any]], demo: bool) -> None:
    if not demo and any((n.get("params") or {}).get("simulation_mode") for n in nodes):
        raise RuntimeError("simulation_mode does not train anything and saves no model. Remove it. Only when the person asked "
                           "for a demonstration without training, pass demo=true.")
