"""Knowing the nodes and templates, and reading, checking, building and organising workflows."""

from __future__ import annotations

import uuid
from typing import Any

from latentflow.assistant.tools.base import Tool, text
from latentflow.assistant.tools.edits import apply_changes, check_settings, insert_nodes, refuse_fake_training, rewire
from latentflow.assistant.tools.layout import arrange
from latentflow.assistant.tools.studio import call
from latentflow.core.registry import NodeRegistry

_NODES = {"type": "array", "description": "Nodes: {id, type, params, position?}", "items": {"type": "object"}}
_EDGES = {"type": "array", "description": "Wires: {source, source_handle, target, target_handle}", "items": {"type": "object"}}


def _handles(edge: dict[str, Any]) -> dict[str, Any]:
    return {"source": edge.get("source"), "target": edge.get("target"),
            "source_handle": edge.get("source_handle") or edge.get("sourceHandle"),
            "target_handle": edge.get("target_handle") or edge.get("targetHandle")}


def _graph(name: str, nodes: list[dict], edges: list[dict]) -> dict[str, Any]:
    return {"name": name,
            "nodes": [{"id": n["id"], "type": n.get("type") or n.get("specType"), "params": n.get("params") or {},
                       "position": n.get("position") or {"x": 0, "y": 0}} for n in nodes],
            "edges": [{"id": e.get("id") or f"e{i}", **_handles(e)} for i, e in enumerate(edges)]}


async def node_types(category: str = "") -> Any:
    return [{"type": s.type, "title": s.title, "category": s.category, "does": s.description}
            for s in NodeRegistry.list_specs() if not category or s.category.lower() == category.lower()]


async def node_type(type: str) -> Any:  # noqa: A002 - the name the model sees
    found = next((s for s in NodeRegistry.list_specs() if s.type == type), None)
    if not found:
        raise RuntimeError(f"No node type '{type}'. Use list_node_types.")
    return {"type": found.type, "title": found.title, "does": found.description,
            "inputs": [{"id": p.id, "type": p.port_type, "required": p.required} for p in found.inputs],
            "outputs": [{"id": p.id, "type": p.port_type} for p in found.outputs],
            "params": [{"name": p.name, "default": p.default, "help": p.description or None,
                        # every choice with what it does (and whether training refuses it)
                        "options": (p.option_help or {o: "" for o in p.options}) if p.options else None}
                       for p in found.params]}


async def templates() -> Any:
    return [{"id": t.get("id"), "name": t.get("name"), "about": t.get("description"),
             "models": t.get("model_tags"), "needs": (t.get("availability") or {}).get("needs")}
            for t in await call("GET", "/api/templates")]


async def template(id: str) -> Any:  # noqa: A002
    for t in await call("GET", "/api/templates"):
        if id in (t.get("id"), t.get("name")):
            return _graph(t["name"], t["nodes"], t["edges"])
    raise RuntimeError(f"No template '{id}'. Use list_templates.")


async def _tab(tab_id: str) -> dict[str, Any]:
    tabs = await call("GET", "/api/workspaces")
    found = next((t for t in tabs if t["tab_id"] == tab_id), None)
    if not found:
        raise RuntimeError(f"No tab '{tab_id}'. Open tabs: " + ", ".join(f"{t['tab_id']} ({t['name']})" for t in tabs))
    return found


async def open_tabs() -> Any:
    return [{"tab_id": t["tab_id"], "name": t["name"], "active": bool(t.get("is_active"))} for t in await call("GET", "/api/workspaces")]


async def read_tab(tab_id: str) -> Any:
    tab = await _tab(tab_id)
    return _graph(tab["name"], tab["graph"].get("nodes", []), tab["graph"].get("edges", []))


async def validate(name: str, nodes: list[dict], edges: list[dict]) -> Any:
    return await call("POST", "/api/graph/validate", _graph(name, nodes, edges))


async def _push(tab_id: str, name: str, nodes: list[dict], edges: list[dict]) -> Any:
    graph = _graph(name, nodes, edges)
    await call("POST", "/api/workspaces/push", {
        "tab_id": tab_id, "name": name, "activate": True,
        "nodes": [{**n, "specType": n["type"]} for n in graph["nodes"]],
        "edges": [{"id": e["id"], "source": e["source"], "target": e["target"], "sourceHandle": e["source_handle"],
                   "targetHandle": e["target_handle"]} for e in graph["edges"]]})
    return graph


async def _place(tab_id: str, graph: dict[str, Any]) -> dict[str, Any]:
    pushed = await _push(tab_id, graph["name"], graph["nodes"], graph["edges"])
    checked = await call("POST", "/api/graph/validate", pushed)
    return {"tab_id": tab_id, "valid": checked["valid"], "issues": [i["message"] for i in checked["issues"]],
            "nodes": [f"{n['id']} ({n['type']})" for n in pushed["nodes"]]}


def _new_tab() -> str:
    return f"assistant_{uuid.uuid4().hex[:8]}"


async def _changed(graph: dict[str, Any], changes: dict | None, remove_nodes: list[str] | None, demo: bool,
                   insert: list[dict] | None = None, add_nodes: list[dict] | None = None, connect: list[dict] | None = None,
                   disconnect: list[dict] | None = None) -> dict[str, Any]:
    # an insert without 'after' is a new node that the wires in connect place
    placed = [i for i in insert or [] if i.get("after")]
    add_nodes = [*(add_nodes or []), *(i for i in insert or [] if not i.get("after"))]
    changed = insert_nodes(apply_changes(graph, changes or {}, remove_nodes or []), placed)
    if add_nodes or connect or disconnect:
        changed = rewire(changed, add_nodes or [], connect or [], disconnect or [])
    refuse_fake_training(changed["nodes"], demo)
    return changed


async def create_from_template(template_id: str, name: str, changes: dict | None = None, remove_nodes: list[str] | None = None,
                               demo: bool = False, insert: list[dict] | None = None, add_nodes: list[dict] | None = None,
                               connect: list[dict] | None = None, disconnect: list[dict] | None = None) -> Any:
    graph = await _changed(await template(template_id), changes, remove_nodes, demo, insert, add_nodes, connect, disconnect)
    return await _place(_new_tab(), {**graph, "name": name})


async def check_create(template_id: str, name: str = "", changes: dict | None = None, remove_nodes: list[str] | None = None,
                       demo: bool = False, insert: list[dict] | None = None, add_nodes: list[dict] | None = None,
                       connect: list[dict] | None = None, disconnect: list[dict] | None = None) -> None:
    await _changed(await template(template_id), changes, remove_nodes, demo, insert, add_nodes, connect, disconnect)


async def update_tab(tab_id: str, changes: dict | None = None, remove_nodes: list[str] | None = None, demo: bool = False,
                     insert: list[dict] | None = None, add_nodes: list[dict] | None = None, connect: list[dict] | None = None,
                     disconnect: list[dict] | None = None) -> Any:
    return await _place(tab_id, await _changed(await read_tab(tab_id), changes, remove_nodes, demo, insert, add_nodes, connect, disconnect))


async def check_update(tab_id: str, changes: dict | None = None, remove_nodes: list[str] | None = None, demo: bool = False,
                       insert: list[dict] | None = None, add_nodes: list[dict] | None = None, connect: list[dict] | None = None,
                       disconnect: list[dict] | None = None) -> None:
    await _changed(await read_tab(tab_id), changes, remove_nodes, demo, insert, add_nodes, connect, disconnect)


async def check_show(name: str, nodes: list[dict], edges: list[dict], replace_tab_id: str = "", demo: bool = False) -> None:
    refuse_fake_training(nodes, demo)
    if replace_tab_id:
        await _tab(replace_tab_id)  # replacing needs a tab that exists
    unknown = sorted({str(n.get("type") or n.get("specType")) for n in nodes} - set(NodeRegistry.all_types()))
    if unknown:
        raise RuntimeError(f"Unknown node types: {', '.join(unknown)}. Use list_node_types.")
    specs = {s.type: s for s in NodeRegistry.list_specs()}
    for node in nodes:
        check_settings(specs.get(str(node.get("type") or node.get("specType"))), str(node.get("id")), node.get("params") or {}, {})
    [_handles(e) for e in edges]


async def show_workflow(name: str, nodes: list[dict], edges: list[dict], replace_tab_id: str = "", demo: bool = False) -> Any:
    await check_show(name, nodes, edges, replace_tab_id, demo)
    if not any(n.get("position") for n in nodes):
        nodes = arrange(nodes, [_handles(e) for e in edges])
    return await _place(replace_tab_id or _new_tab(), _graph(name, nodes, edges))


async def organise(tab_id: str) -> Any:
    tab = await _tab(tab_id)
    graph = _graph(tab["name"], tab["graph"].get("nodes", []), tab["graph"].get("edges", []))
    await _push(tab_id, tab["name"], arrange(graph["nodes"], graph["edges"]), graph["edges"])
    return {"organised": len(graph["nodes"])}


_CHANGES = {"type": "object", "description": "Only the settings to change: {node_id: {setting: value}}, with the exact ids and setting names get_template shows"}
_REMOVE = {"type": "array", "items": {"type": "string"}, "description": "Node ids to take out"}
_INSERT = {"type": "array", "items": {"type": "object"},
           "description": "Nodes to add on a wire: [{type, after: node id, output?: its output port, params?}]; "
                          "after -> new node -> what 'after' fed before. Example: add noise to the dataset pictures with "
                          "{type: 'image_add_noise', after: '<dataset loader id>', output: 'media', params: {amount: 0.05}}"}
_ADD = {"type": "array", "items": {"type": "object"}, "description": "New nodes: [{id, type, params?}]; wire them with connect"}
_WIRES = {"type": "array", "items": {"type": "object"},
          "description": "Wires: [{source, source_handle, target, target_handle}] with output and input port ids from get_node_type"}
_DEMO = {"type": "boolean", "description": "True only if the person asked for a simulation that trains nothing"}


WORKFLOW_TOOLS = [
    Tool("list_node_types", "Every node of the studio with what it does; optionally one category.", {"category": text("Category name")}, node_types),
    Tool("get_node_type", "Ports and settings (defaults, options) of one node type.", {"type": text("Node type")}, node_type, ("type",)),
    Tool("list_templates", "Shipped and saved workflow templates and what each one needs.", {}, templates),
    Tool("get_template", "Nodes and wires of a template.", {"id": text("Template id or name")}, template, ("id",)),
    Tool("list_tabs", "Workflow tabs open in the studio.", {}, open_tabs),
    Tool("read_tab", "Nodes, settings and wires of an open tab.", {"tab_id": text("Tab id")}, read_tab, ("tab_id",)),
    Tool("validate_workflow", "Check a workflow without running it: wiring, support and missing files.",
         {"name": text("Name"), "nodes": _NODES, "edges": _EDGES}, validate, ("name", "nodes", "edges")),
    Tool("create_from_template", "PREFERRED way to build: copy a template into a new tab, changing only the settings you name "
         "and adding nodes on wires with insert.",
         {"template_id": text("Template id"), "name": text("Short name that describes THIS new workflow"), "changes": _CHANGES,
          "remove_nodes": _REMOVE, "insert": _INSERT, "add_nodes": _ADD, "connect": _WIRES, "disconnect": _WIRES, "demo": _DEMO},
         create_from_template, ("template_id", "name"), action=True, canvas=True, check=check_create),
    Tool("update_tab", "Change settings of nodes in an open tab, add nodes on a wire (insert) or remove nodes; everything else stays.",
         {"tab_id": text("Tab id"), "changes": _CHANGES, "remove_nodes": _REMOVE, "insert": _INSERT, "add_nodes": _ADD,
          "connect": _WIRES, "disconnect": _WIRES, "demo": _DEMO}, update_tab, ("tab_id",), action=True, canvas=True,
         check=check_update),
    Tool("show_workflow", "Put a hand built workflow on the canvas; only when no template fits. Opens a new tab unless replace_tab_id is given.",
         {"name": text("Tab name"), "nodes": _NODES, "edges": _EDGES,
          "replace_tab_id": text("Tab whose whole content is replaced; leave empty unless the person asked for that"), "demo": _DEMO},
         show_workflow, ("name", "nodes", "edges"), action=True, canvas=True, check=check_show),
    Tool("organise_tab", "Rearrange the nodes of a tab so the flow reads left to right; nothing else changes.",
         {"tab_id": text("Tab id")}, organise, ("tab_id",), action=True, canvas=True),
]
