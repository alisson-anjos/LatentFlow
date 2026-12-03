"""Example LatentFlow Custom Module.

Rename this folder from `_example_module` to `example_module` (removing the leading `_`)
and restart LatentFlow to see this custom node appear in Modular Blocks!
"""
from __future__ import annotations

from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType


@register_node
class ExampleColorBalanceNode(BaseNode):
    spec = NodeSpec(
        type="example_color_balance",
        title="Example Color Balance",
        category="Data",
        icon="sliders",
        accent="#ec4899",
        description="Starter custom module node demonstrating typed ports, parameters, and optional i18n.",
        inputs=[
            PortSpec(id="media", label="Media (Img/Vid)", port_type=PortType.MEDIA_BATCH, required=True),
        ],
        outputs=[
            PortSpec(id="media", label="Balanced Media", port_type=PortType.MEDIA_BATCH),
        ],
        params=[
            ParamSpec(
                name="temperature",
                label="Color Temperature",
                kind="number",
                default=0.0,
                min=-1.0,
                max=1.0,
                step=0.05,
                description="Shift color warmth (-1 cool to +1 warm).",
            ),
            ParamSpec(
                name="preserve_luminance",
                label="Preserve Luminance",
                kind="boolean",
                default=True,
                description="Keep overall image brightness constant during balance adjustment.",
            ),
        ],
    )
