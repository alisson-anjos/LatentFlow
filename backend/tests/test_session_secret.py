from __future__ import annotations

from pathlib import Path

from latentflow.core import auth


def test_tokens_survive_a_restart_and_differ_between_installations(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LATENTFLOW_DB_PATH", str(tmp_path / "one" / "db.sqlite"))
    (tmp_path / "one").mkdir()
    first = auth._compute_token("password")
    auth._session_secrets.clear()  # what a restart does
    assert auth._compute_token("password") == first
    assert (tmp_path / "one" / ".session_secret").stat().st_mode & 0o077 == 0
    monkeypatch.setenv("LATENTFLOW_DB_PATH", str(tmp_path / "two" / "db.sqlite"))
    (tmp_path / "two").mkdir()
    assert auth._compute_token("password") != first
