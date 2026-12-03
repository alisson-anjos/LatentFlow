import latentflow.nodes  # noqa: F401
from latentflow.core.registry import NodeRegistry
from latentflow.nodes.help import NOT_AVAILABLE, merged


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

