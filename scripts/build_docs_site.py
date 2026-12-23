#!/usr/bin/env python3
"""Generates the static GitHub Pages documentation data (docs_site/docs_data.json)
directly from the live LatentFlow NodeRegistry, Model Adapters, and templates/ directory.
Run automatically by .github/workflows/pages.yml on every push to main.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

import latentflow.nodes  # noqa: E402, F401
from latentflow.core.availability import annotate_template  # noqa: E402
from latentflow.core.registry import NodeRegistry  # noqa: E402
from latentflow.execution import implemented_node_types  # noqa: E402
from latentflow.models.plugin_registry import list_model_plugins  # noqa: E402
from latentflow.training.backends import FAMILIES  # noqa: E402

OWN_ENGINE = {"trainer_engine", "platos_key"}


def main() -> None:
    out_dir = REPO_ROOT / "docs_site"
    out_dir.mkdir(parents=True, exist_ok=True)

    running = implemented_node_types() | OWN_ENGINE | {"reroute"}
    nodes = []
    for spec in sorted(NodeRegistry.list_specs(), key=lambda s: (s.category, s.title)):
        nodes.append(
            {
                "type": spec.type,
                "title": spec.title,
                "category": spec.category,
                "accent": spec.accent,
                "description": spec.description,
                "implemented": spec.type in running,
                "inputs": [
                    {
                        "id": p.id,
                        "label": p.label,
                        "port_type": p.port_type.value,
                        "required": p.required,
                        "color": p.color,
                        "description": p.description,
                    }
                    for p in spec.inputs
                ],
                "outputs": [
                    {
                        "id": p.id,
                        "label": p.label,
                        "port_type": p.port_type.value,
                        "color": p.color,
                        "description": p.description,
                    }
                    for p in spec.outputs
                ],
                "params": [
                    {
                        "name": pm.name,
                        "label": pm.label,
                        "kind": pm.kind,
                        "default": pm.default,
                        "options": pm.options,
                        "option_help": pm.option_help,
                        "min": pm.min,
                        "max": pm.max,
                        "visible_when": pm.visible_when,
                        "description": pm.description,
                    }
                    for pm in spec.params
                ],
            }
        )

    templates = []
    for tf in sorted((REPO_ROOT / "templates").glob("*.json")):
        d = annotate_template(json.loads(tf.read_text(encoding="utf-8")))
        templates.append(
            {
                "file": tf.name,
                "number": tf.name.split("_", 1)[0],
                "id": d.get("id", tf.stem),
                "name": d.get("name", tf.stem),
                "badge": d.get("badge", ""),
                "modality": d.get("modality", "image"),
                "family": d.get("model_family") or d.get("family") or "Tools",
                "tags": d.get("tags") or [],
                "vram": d.get("vram", ""),
                "description": d.get("description") or d.get("tagline") or "",
                "node_count": len(d.get("nodes", [])),
                "node_types": sorted({n["type"] for n in d.get("nodes", [])}),
                "runnable": d["availability"]["runnable"],
                "needs": [n for n in d["availability"]["needs"] if not n.startswith("your dataset")],
            }
        )

    architecture = next(p for p in NodeRegistry.get("dit_model").spec.params if p.name == "architecture")
    models = [
        {
            "name": m.arch_key, "family": m.family, "modality": m.modality, "params": m.params_label,
            "latent_channels": m.latent_channels, "text_dim": m.text_dim, "spatial": m.spatial_compression,
            "temporal": m.temporal_compression, "trains": m.family in FAMILIES,
            "summary": (architecture.option_help or {}).get(m.arch_key, ""),
        }
        for m in list_model_plugins()
    ]
    uses = {t["number"]: (REPO_ROOT / "templates" / t["file"]).read_text(encoding="utf-8") for t in templates}
    for model in models:
        model["templates"] = [number for number, text in uses.items() if f'"architecture": "{model["name"]}"' in text]

    from latentflow.mcp_server import MCP_TOOLS

    mcp = [{"name": t["name"], "description": t["description"]} for t in MCP_TOOLS]
    from latentflow import __version__

    payload = {
        "version": __version__,
        "node_count": len(nodes),
        "template_count": len(templates),
        "nodes": nodes,
        "templates": templates,
        "models": models,
        "mcp_tools": mcp,
    }
    out_file = out_dir / "docs_data.json"
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {out_file} ({len(nodes)} nodes, {len(templates)} templates)")


if __name__ == "__main__":
    main()
