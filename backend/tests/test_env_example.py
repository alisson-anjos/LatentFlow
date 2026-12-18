"""Every LATENTFLOW_* setting the code reads is documented in .env.example."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = re.compile(r"LATENTFLOW_[A-Z][A-Z0-9_]*")


def test_env_example_lists_every_setting() -> None:
    used = {name for file in (ROOT / "backend" / "latentflow").rglob("*.py")
            for name in NAME.findall(file.read_text(encoding="utf-8"))}
    documented = set(NAME.findall((ROOT / ".env.example").read_text(encoding="utf-8")))
    assert not used - documented, f"add to .env.example: {sorted(used - documented)}"
