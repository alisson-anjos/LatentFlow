from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("module", ["latentflow.execution", "latentflow.transforms", "latentflow.streams",
                                    "latentflow.training.config", "latentflow.engine", "latentflow.main"])
def test_every_entry_point_imports_on_its_own(module: str) -> None:
    done = subprocess.run([sys.executable, "-c", f"import {module}"], cwd=BACKEND, capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr[-1500:]
