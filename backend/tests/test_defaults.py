from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

import latentflow.nodes  # noqa: F401  (registers every node)
from latentflow.core import NodeRegistry
from latentflow.engine.dataset_stream import resolve_dataset_selection

TEMPLATES = Path(__file__).resolve().parents[2] / "templates"


def _defaults(node_type: str) -> dict:
    return {p.name: p.default for p in NodeRegistry.get(node_type).spec.params}


def test_default_loader_uses_every_sample(tmp_path: Path) -> None:
    for i in range(37):
        Image.new("RGB", (4, 4)).save(tmp_path / f"{i:02d}.png")
    for mode in (None, "all_once", "continuous_loop"):
        params = {**_defaults("dataset_loader"), "source_uri": str(tmp_path)}
        if mode:
            params["iteration_mode"] = mode
        assert len(resolve_dataset_selection("n", params).files) == 37, mode
    assert len(resolve_dataset_selection("n", {"source_uri": str(tmp_path)}).files) == 37


def test_defaults_do_not_alter_or_invent_data() -> None:
    augment = _defaults("dataset_augment")
    assert augment["hflip_prob"] == augment["color_jitter"] == augment["caption_dropout"] == 0
    assert _defaults("dataset_loader")["trigger_word"] == ""


def test_templates_only_use_existing_select_options() -> None:
    bad = []
    for path in TEMPLATES.glob("*.json"):
        for node in json.loads(path.read_text())["nodes"]:
            specs = {p.name: p for p in NodeRegistry.get(node["type"]).spec.params}
            for name, value in node["params"].items():
                spec = specs.get(name)
                if spec is not None and spec.kind == "select" and spec.options:
                    options = [o["value"] if isinstance(o, dict) else o for o in spec.options]
                    if value not in options:
                        bad.append(f"{path.name}: {node['type']}.{name}={value!r}")
    assert not bad, "\n".join(bad)


def test_model_preset_lists_can_be_filtered_by_family() -> None:
    for node_type, name in (("text_encoder", "encoder_arch"), ("vae_encoder", "vae_type"), ("vae_decoder", "vae_type"), ("dit_model", "architecture")):
        param = next(p for p in NodeRegistry.get(node_type).spec.params if p.name == name)
        assert param.option_groups and set(param.option_groups) == set(param.options), node_type
