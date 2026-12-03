"""One node per registered image operation (see ``latentflow.transforms``)."""

from __future__ import annotations

from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType
from latentflow.transforms import OPERATIONS, ImageOp
from latentflow.transforms.base import flag

STREAM_PORTS = (("media", "Media Stream", PortType.MEDIA_BATCH, True), ("text", "Prompts", PortType.TEXT_BATCH, False),
                ("guide", "Guide Media", PortType.GUIDE_BATCH, False))


def _spec(op: ImageOp) -> NodeSpec:
    params: list[ParamSpec] = list(op.params)
    if not op.on_guides:
        params.append(flag("apply_to_guides", "Also apply to guide pictures", False))
    return NodeSpec(
        type=op.name, title=op.title, category=op.family, icon=op.icon, accent=op.accent, description=op.description,
        inputs=[PortSpec(id=i, label=label, port_type=kind, required=needed) for i, label, kind, needed in STREAM_PORTS],
        outputs=[PortSpec(id=i, label=label, port_type=kind) for i, label, kind, _ in STREAM_PORTS],
        params=params,
    )


for _op in OPERATIONS.values():
    register_node(type(f"ImageOp_{_op.name}", (BaseNode,), {"spec": _spec(_op)}))
