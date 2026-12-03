from __future__ import annotations

import json
from pathlib import Path

TEMPLATES = Path(__file__).resolve().parents[2] / "templates"


def test_templates_with_references_show_them_going_into_the_autoencoder() -> None:
    for path in sorted(TEMPLATES.glob("*.json")):
        graph = json.loads(path.read_text(encoding="utf-8"))
        kinds = {n["id"]: n["type"] for n in graph["nodes"]}
        targets = {kinds[e["target"]] for e in graph["edges"] if (e.get("source_handle") or e.get("sourceHandle")) == "guide"}
        if targets:
            assert "vae_encoder" in targets, f"{path.name}: guides are not wired into the VAE Encoder"
