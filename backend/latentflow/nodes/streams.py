"""One node per registered stream operation (see ``latentflow.streams``)."""

from __future__ import annotations

from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, PortSpec
from latentflow.streams import STREAMS, StreamNode


def _spec(node: StreamNode) -> NodeSpec:
    def ports(items):
        return [PortSpec(id=p.id, label=p.label, port_type=p.kind, required=p.required) for p in items]

    return NodeSpec(type=node.name, title=node.title, category=node.category, icon=node.icon, accent=node.accent,
                    description=node.description, inputs=ports(node.inputs), outputs=ports(node.outputs),
                    params=list(node.params), adds=node.adds)


for _node in STREAMS.values():
    register_node(type(f"Stream_{_node.name}", (BaseNode,), {"spec": _spec(_node)}))
