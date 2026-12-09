"""The models are LatentFlow's own PyTorch code: no model or training framework may creep back in."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {"diffusers", "peft"}
#: Optional inference only; training and native model implementations stay independent.
#: (GPTQ calibration only runs a model forward on sample text to measure its layers' inputs.)
TRANSFORMERS_ALLOWED: set[str] = {
    "vlm/transformers_backend.py",
    "vlm/features.py",
    "vlm/molmo3_grounding.py",
    "engine/model_tools/calibration.py",
}


def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_no_model_frameworks_are_imported() -> None:
    offences = []
    for path in (ROOT / "latentflow").rglob("*.py"):
        relative = path.relative_to(ROOT / "latentflow").as_posix()
        used = _imports(path)
        offences += [f"{relative}: {name}" for name in used & FORBIDDEN]
        if "transformers" in used and relative not in TRANSFORMERS_ALLOWED:
            offences.append(f"{relative}: transformers")
    assert not offences, offences


def test_dependencies_do_not_list_model_frameworks() -> None:
    declared = (ROOT / "pyproject.toml").read_text()
    assert "diffusers" not in declared and "peft" not in declared
