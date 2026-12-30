from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from latentflow.core.availability import annotate_template
from latentflow.main import app

TEMPLATES = Path(__file__).resolve().parents[2] / "templates"


def test_templates_announce_whether_they_can_run(tmp_path) -> None:
    status = {p.stem[:2]: annotate_template(json.loads(p.read_text()))["availability"] for p in TEMPLATES.glob("*.json")}
    for number in ("00", "01", "02", "04", "05", "07", "09", "10", "11", "12", "15", "17", "34", "35"):
        assert status[number]["runnable"], (number, status[number]["missing"])
    template = json.loads(next(TEMPLATES.glob("16_*.json")).read_text())
    missing = str(tmp_path / "missing_dataset")
    for node in template["nodes"]:
        if node["type"] == "dataset_loader":
            node["params"]["source_uri"] = missing
    assert f"your dataset in {missing}" in annotate_template(template)["availability"]["needs"]
    assert all("availability" in t for t in TestClient(app).get("/api/templates").json())


def test_download_that_cannot_fit_is_refused(monkeypatch) -> None:
    import huggingface_hub
    import pytest
    from types import SimpleNamespace

    from latentflow.models.common.downloads import ensure_space

    huge = SimpleNamespace(siblings=[SimpleNamespace(rfilename="a.safetensors", size=10**18)])
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda self, *a, **k: huge)
    with pytest.raises(RuntimeError, match="Not enough disk space"):
        ensure_space("org/huge", ["*.safetensors"])


def test_dropped_models_are_gone() -> None:
    from latentflow.core import NodeRegistry

    options = {o for node, name in (("dit_model", "architecture"), ("vae_encoder", "vae_type"), ("text_encoder", "encoder_arch"))
               for p in NodeRegistry.get(node).spec.params if p.name == name for o in p.options}
    assert "LTX-2.5" in options
    assert not [o for o in options if "LTX-Video" in o or "Qwen-Image 1.0" in o or o == "Qwen-Image"]


def test_every_workflow_with_a_base_model_is_tagged_with_it() -> None:
    for path in TEMPLATES.glob("*.json"):
        template = json.loads(path.read_text())
        tags = annotate_template(template)["model_tags"]
        backbones = [n for n in template["nodes"] if n["type"] == "dit_model"]
        assert bool(tags) == bool(backbones), (path.name, tags)
        if tags:
            family = str(template.get("model_family", "")).replace(" ", "").lower()
            assert any(family.split("-")[0].split(".")[0] in tag.replace(" ", "").lower() for tag in tags), (path.name, family, tags)


def test_every_magi2_template_can_run() -> None:
    for path in TEMPLATES.glob("*magi2*.json"):
        status = annotate_template(json.loads(path.read_text()))["availability"]
        assert status["runnable"], (path.name, status["missing"])
