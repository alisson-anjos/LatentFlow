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
from latentflow.core.registry import NodeRegistry  # noqa: E402


def main() -> None:
    out_dir = REPO_ROOT / "docs_site"
    out_dir.mkdir(parents=True, exist_ok=True)

    nodes = []
    for spec in sorted(NodeRegistry.list_specs(), key=lambda s: (s.category, s.title)):
        nodes.append(
            {
                "type": spec.type,
                "title": spec.title,
                "category": spec.category,
                "accent": spec.accent,
                "description": spec.description,
                "inputs": [
                    {
                        "id": p.id,
                        "label": p.label,
                        "port_type": p.port_type.value,
                        "required": p.required,
                        "color": p.color,
                    }
                    for p in spec.inputs
                ],
                "outputs": [
                    {
                        "id": p.id,
                        "label": p.label,
                        "port_type": p.port_type.value,
                        "color": p.color,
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
        d = json.loads(tf.read_text(encoding="utf-8"))
        templates.append(
            {
                "file": tf.name,
                "id": d.get("id", tf.stem),
                "name": d.get("name", tf.stem),
                "badge": d.get("badge", ""),
                "modality": d.get("modality", "image"),
                "family": d.get("model_family") or d.get("family") or "",
                "description": d.get("description") or d.get("tagline") or "",
                "node_count": len(d.get("nodes", [])),
            }
        )

    payload = {
        "version": "0.16.0",
        "node_count": len(nodes),
        "template_count": len(templates),
        "nodes": nodes,
        "templates": templates,
    }
    out_file = out_dir / "docs_data.json"
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {out_file} ({len(nodes)} nodes, {len(templates)} templates)")


if __name__ == "__main__":
    main()
