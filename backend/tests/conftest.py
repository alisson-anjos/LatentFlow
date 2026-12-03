from __future__ import annotations

from pathlib import Path
import pytest


@pytest.fixture(autouse=True)
def _isolated_sqlite_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure pytest never pollutes the user's real workspace/latentflow.db."""
    monkeypatch.setenv("LATENTFLOW_DB_PATH", str(tmp_path / "pytest_latentflow.db"))
