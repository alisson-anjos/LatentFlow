from __future__ import annotations

from typing import Callable, Type
from .types import NodeSpec


class BaseNode:
    """Base class for all modular LatentFlow nodes."""

    spec: NodeSpec
    training_steps_param: str | None = None  # Standalone optimizer loop in a graph pass

    @classmethod
    def get_spec(cls) -> NodeSpec:
        return cls.spec

    @classmethod
    def default_params(cls) -> dict:
        return {p.name: p.default for p in cls.spec.params}


class NodeRegistry:
    """Central registry of all available node types (extensible via plugins)."""

    _nodes: dict[str, Type[BaseNode]] = {}

    @classmethod
    def register(cls, node_cls: Type[BaseNode]) -> Type[BaseNode]:
        node_type = node_cls.spec.type
        cls._nodes[node_type] = node_cls
        return node_cls

    @classmethod
    def get(cls, node_type: str) -> Type[BaseNode] | None:
        return cls._nodes.get(node_type)

    @classmethod
    def list_specs(cls) -> list[NodeSpec]:
        return [n.get_spec() for n in cls._nodes.values()]

    @classmethod
    def all_types(cls) -> list[str]:
        return list(cls._nodes.keys())


def register_node(node_cls: Type[BaseNode]) -> Type[BaseNode]:
    return NodeRegistry.register(node_cls)
