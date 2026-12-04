"""Example LatentFlow Custom Module (`_example_module`), plugin API 1.x.

Rename this folder from `_example_module` to `example_module` (removing the leading `_`) and
restart LatentFlow to see the custom node, the API route and the top bar button appear.

What this file demonstrates (see docs/CUSTOM_MODULES.md for the full contract):
  * one APIRouter under the module's own prefix `/api/custom-modules/example/` (routes outside
    `/api/` are rejected; routes that collide with core or another module are not mounted);
  * a declarative UIExtensionSpec whose id is namespaced with the folder (`example_module`);
    web/index.js registers the same id to add a modal to that button;
  * a node + executor guarded against double registration (a forced reload re-imports this file).

Trust note: this code runs inside the LatentFlow backend with full privileges. Do not do work at
import time beyond registration (no network calls, no downloads, no subprocesses).
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from latentflow.core.custom_modules import UIExtensionSpec, register_module_router, register_ui_extension
from latentflow.core.registry import BaseNode, NodeRegistry, register_node
from latentflow.core.types import GraphNode, NodeSpec, ParamSpec, PortSpec, PortType
from latentflow.execution.core import ExecutionContext, NodeResult, executor, implemented_node_types, stream

# Keep every route under /api/custom-modules/<your-module>/: it is covered by authentication and
# stays clear of core routes (a colliding router is not mounted).
router = APIRouter(prefix="/api/custom-modules/example", tags=["custom:example_module"])


@router.get("/ping")
def example_ping() -> dict[str, str]:
    return {"status": "ok", "module": "example_module"}


register_module_router(router)
# Declarative button (data only). It is shown even in safe mode, when web/index.js is not loaded.
register_ui_extension(
    UIExtensionSpec(
        id="example_module",
        title="Example Plugin",
        subtitle="Starter UI panel registered from custom_modules/_example_module",
        icon="sparkles",
        accent="#ec4899",
        slot="topbar",
    )
)


if NodeRegistry.get("example_color_balance") is None:

    @register_node
    class ExampleColorBalanceNode(BaseNode):
        spec = NodeSpec(
            type="example_color_balance",
            title="Example Color Balance",
            category="Data",
            icon="sliders",
            accent="#ec4899",
            description="Starter custom module node demonstrating typed ports, parameters, UI hooks, and optional i18n.",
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


if "example_color_balance" not in implemented_node_types():

    @executor("example_color_balance")
    async def _run_example_color_balance(
        node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext
    ) -> NodeResult:
        items = stream(inputs.get("media"))
        return NodeResult(values={"media": items}, label="Balanced", value=f"{len(items)} items")
