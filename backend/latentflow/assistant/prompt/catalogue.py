"""The studio's parts, listed from the registry and the training backends."""

from __future__ import annotations

from functools import lru_cache

from latentflow.core.registry import NodeRegistry


@lru_cache(maxsize=1)
def catalogue() -> str:
    from latentflow.training.backends import FAMILIES

    groups: dict[str, list[str]] = {}
    for spec in NodeRegistry.list_specs():
        groups.setdefault(spec.category, []).append(spec.type)
    nodes = "\n".join(f"- {category}: {', '.join(sorted(types))}" for category, types in sorted(groups.items()))
    return (f"## Catalogue (generated from this installation)\nModel families that can train: {', '.join(sorted(FAMILIES))}.\n\n"
            f"Node types by category (call get_node_type for ports and settings):\n{nodes}")
