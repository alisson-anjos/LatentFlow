"""Seeing a workflow whole: its JSON with every setting (hidden defaults included), or a drawing of it with the
problems marked."""

from __future__ import annotations

import json
from typing import Any

from latentflow.assistant.tools.base import LIMIT, Pictured, Tool, text
from latentflow.assistant.tools.diagram import draw
from latentflow.assistant.tools.studio import call
from latentflow.assistant.tools.workflows import _graph, _tab
from latentflow.core.registry import NodeRegistry


async def _loaded(tab_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tab = await _tab(tab_id)
    raw = tab["graph"].get("nodes", [])
    graph = _graph(tab["name"], raw, tab["graph"].get("edges", []))
    for node, saved in zip(graph["nodes"], raw):
        node.update({k: True for k in ("bypassed", "collapsed") if saved.get(k)})
    checked = await call("POST", "/api/graph/validate", graph)
    return graph, checked["issues"]


def full_settings(node: dict[str, Any]) -> dict[str, Any]:
    """Every setting of a node: what the person (or template) set, and the defaults it silently runs with."""
    spec = next((s for s in NodeRegistry.list_specs() if s.type == node["type"]), None)
    defaults = {p.name: p.default for p in spec.params} if spec else {}
    return {"set": node["params"], "defaults": {k: v for k, v in defaults.items() if k not in node["params"]}}


async def workflow_json(tab_id: str, nodes: list[str] | None = None) -> Any:
    graph, issues = await _loaded(tab_id)
    wanted = set(nodes or [])
    chosen = [n for n in graph["nodes"] if not wanted or n["id"] in wanted or n["type"] in wanted]
    if wanted and not chosen:
        raise RuntimeError("No such nodes. Present: " + ", ".join(f"{n['id']} ({n['type']})" for n in graph["nodes"]))
    result = {"name": graph["name"], "issues": [{"node": i.get("node_id"), "level": i["level"], "message": i["message"]} for i in issues],
              "nodes": [{**{k: v for k, v in n.items() if k != "params"}, **full_settings(n)} for n in chosen],
              "edges": [f"{e['source']}.{e['source_handle']} -> {e['target']}.{e['target_handle']}" for e in graph["edges"]
                        if not wanted or e["source"] in {n["id"] for n in chosen} or e["target"] in {n["id"] for n in chosen}]}
    if len(json.dumps(result, default=str)) <= LIMIT:
        return result
    # too big at once: the settings people set, without defaults, and how to ask for the rest
    result["nodes"] = [{"id": n["id"], "type": n["type"], "set": n["params"]} for n in chosen]
    result["note"] = "Large workflow: defaults left out. Ask again with 'nodes' naming a few ids to see everything about them."
    if len(json.dumps(result, default=str)) > LIMIT:
        result["nodes"] = [f"{n['id']} ({n['type']})" for n in chosen]
    return result


async def workflow_picture(tab_id: str) -> Any:
    graph, issues = await _loaded(tab_id)
    if not graph["nodes"]:
        raise RuntimeError("This tab is empty.")
    marked = {i["node_id"]: i["level"] for i in issues if i.get("node_id")}
    lines = [f"- [{i['level']}] {i.get('node_id') or 'workflow'}: {i['message']}" for i in issues] or ["No problems found by validation."]
    return Pictured("Drawing of the saved workflow (not a screenshot). Red or amber outlines mark problems.\n" + "\n".join(lines),
                    [draw(graph, marked)])


def inspect_tools(settings: dict[str, Any]) -> list[Tool]:
    tools = [Tool("workflow_json", "The whole workflow of a tab as JSON: every node's settings including hidden defaults, wires and "
                  "validation problems. For large workflows name the nodes you need.",
                  {"tab_id": text("Tab id"), "nodes": {"type": "array", "items": {"type": "string"}, "description": "Node ids or types; empty for all"}},
                  workflow_json, ("tab_id",))]
    if settings.get("vision"):
        tools.append(Tool("workflow_picture", "LOOK at a drawing of a tab's workflow with the nodes that have problems outlined.",
                          {"tab_id": text("Tab id")}, workflow_picture, ("tab_id",)))
    return tools
