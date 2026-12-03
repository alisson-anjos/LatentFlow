"""A module with a syntax error is otherwise only noticed when a training reaches it."""

from __future__ import annotations

from pathlib import Path

import latentflow


def test_every_module_compiles() -> None:
    for path in sorted(Path(latentflow.__file__).parent.rglob("*.py")):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
