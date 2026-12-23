import json
from pathlib import Path

import pytest

import latentflow.nodes  # noqa: F401
from latentflow.core.port_help import PORT_TYPE_HELP
from latentflow.core.registry import NodeRegistry
from latentflow.core.types import PortSpec, PortType
from latentflow.nodes.help import NOT_AVAILABLE, merged
from latentflow.nodes.help.ports import port_texts

LOCALES = Path(__file__).resolve().parents[2] / "frontend" / "src" / "i18n" / "locales"


def built_in_specs():
    """Only the nodes of this repository: a custom module of the machine may leave ports to the text of their type."""
    return [s for s in NodeRegistry.list_specs() if NodeRegistry.get(s.type).__module__.startswith("latentflow.")]


def test_every_setting_and_every_choice_is_explained() -> None:
    missing = []
    for spec in NodeRegistry.list_specs():
        for param in spec.params:
            if not param.description:
                missing.append(f"{spec.type}.{param.name}")
            for choice in param.options or []:
                if not (param.option_help or {}).get(choice):
                    missing.append(f"{spec.type}.{param.name}={choice}")
    assert not missing, missing


def test_help_only_names_settings_that_exist() -> None:
    specs = {s.type: {p.name: p for p in s.params} for s in NodeRegistry.list_specs()}
    wrong = []
    for node_type, entry in merged().items():
        params = specs.get(node_type)
        if params is None:
            wrong.append(node_type)
            continue
        wrong += [f"{node_type}.{n}" for n in entry["params"] if n not in params]
        for name, choices in entry["options"].items():
            options = (params.get(name).options or []) if name in params else None
            wrong += [f"{node_type}.{name}"] if options is None else [f"{node_type}.{name}={c}" for c in choices if c not in options]
    assert not wrong, wrong


def test_refused_choices_are_marked() -> None:
    adapter = next(s for s in NodeRegistry.list_specs() if s.type == "lora_adapter")
    kinds = next(p for p in adapter.params if p.name == "adapter_type").option_help
    assert kinds["Full Fine-Tune"].startswith(NOT_AVAILABLE) and not kinds["LoKr"].startswith(NOT_AVAILABLE)


def test_every_port_has_its_own_explanation() -> None:
    generic = set(PORT_TYPE_HELP.values())
    missing = [f"{spec.type}.{port.id}" for spec in built_in_specs() for port in (*spec.inputs, *spec.outputs)
               if not port.description or port.description in generic]
    assert not missing, missing


def test_port_texts_only_name_ports_that_exist() -> None:
    specs = {s.type: s for s in NodeRegistry.list_specs()}
    wrong = []
    for node_type, entry in port_texts().items():
        for direction in ("inputs", "outputs"):
            existing = {p.id for p in getattr(specs[node_type], direction)} if node_type in specs else set()
            wrong += [f"{node_type}.{direction}.{name}" for name in entry.get(direction, {}) if name not in existing]
    assert not wrong, wrong


@pytest.mark.parametrize("language", ["es", "pt", "ru", "zh"])
def test_every_port_text_is_translated(language: str) -> None:
    translations = json.loads((LOCALES / f"tooltips_{language}.json").read_text(encoding="utf-8"))
    texts = {p.description for s in built_in_specs() for p in (*s.inputs, *s.outputs)} | set(PORT_TYPE_HELP.values())
    missing = [text for text in sorted(texts) if translations.get(text, text) == text]
    assert not missing, missing


def test_port_without_a_text_is_explained_by_its_type() -> None:
    assert set(PORT_TYPE_HELP) == {kind.value for kind in PortType}
    assert PortSpec(id="x", label="X", port_type=PortType.LATENT).description == PORT_TYPE_HELP["LATENT"]
    assert PortSpec(id="x", label="X", port_type=PortType.LATENT, description="Mine.").description == "Mine."
