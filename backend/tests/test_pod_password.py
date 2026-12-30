"""The pod tools must not carry a password of their own.

The Studio already refuses to run with a built-in default: it prints a one-time password at startup when
none is configured. The tools around it have to agree, otherwise a script that logs into a pod carries a
password that anyone who has read the repository knows.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "pod_e2e_verify.py"


def _load():
    spec = importlib.util.spec_from_file_location("pod_e2e_verify", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_no_password_is_written_into_the_script() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert "podtest-secret-2026" not in source
    # a fallback in the call itself would be a default just as much
    assert 'os.getenv("LATENTFLOW_PASSWORD", "' not in source


def test_a_missing_password_stops_with_advice() -> None:
    module = _load()
    with pytest.raises(SystemExit) as stopped:
        module.resolve_password({})
    message = str(stopped.value)
    assert "LATENTFLOW_PASSWORD" in message
    assert "one-time password" in message


def test_the_password_comes_from_the_environment() -> None:
    module = _load()
    assert module.resolve_password({"LATENTFLOW_PASSWORD": "  s3cret  "}) == "s3cret"
    assert module.resolve_password({"LATENTFLOW_AUTH_TOKEN": "tok"}) == "tok"
    assert module.resolve_password({"LATENTFLOW_PASSWORD": "", "LATENTFLOW_AUTH_TOKEN": "tok"}) == "tok"


def test_the_script_still_runs_without_a_password_set(monkeypatch) -> None:
    """Importing the script must not need the environment: only running it does."""
    monkeypatch.delenv("LATENTFLOW_PASSWORD", raising=False)
    monkeypatch.delenv("LATENTFLOW_AUTH_TOKEN", raising=False)
    module = _load()
    assert callable(module.main)
