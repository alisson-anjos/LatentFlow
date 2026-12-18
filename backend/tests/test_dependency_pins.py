"""Dependencies whose next major release breaks the code stay below it until the code is ported."""

from __future__ import annotations

import re
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_tokenizers_stays_below_1() -> None:
    # tokenizers 1.0 has no Tokenizer.encode / no_padding / no_truncation: every native text encoder would fail
    spec = re.search(r'"tokenizers([^"]*)"', PYPROJECT.read_text(encoding="utf-8")).group(1)
    assert "<1" in spec.replace(" ", ""), spec


def test_the_installed_tokenizers_has_the_api_the_code_uses() -> None:
    from tokenizers import Tokenizer

    assert all(hasattr(Tokenizer, name) for name in ("encode", "decode", "no_padding", "no_truncation", "token_to_id"))


def _names(text: str) -> dict[str, str]:
    """Package name -> pinned version, from a lock file."""
    pins = {}
    for line in text.splitlines():
        match = re.match(r"([A-Za-z0-9_.\-]+)==([^\s;]+)", line)
        if match:
            pins[re.sub(r"[-_.]+", "-", match.group(1)).lower()] = match.group(2)
    return pins


def test_the_lock_covers_every_dependency_of_pyproject() -> None:
    # a dependency added to pyproject.toml without running scripts/lock_deps.sh would be missing from the images
    text = PYPROJECT.read_text(encoding="utf-8")
    block = re.search(r"^dependencies = \[(.*?)^\]", text, re.S | re.M).group(1)
    wanted = {re.sub(r"[-_.]+", "-", re.match(r"[A-Za-z0-9_.\-]+", spec).group(0)).lower()
              for spec in re.findall(r'^\s*"([^"]+)"', block, re.M)}
    locked = _names((PYPROJECT.parent / "requirements.lock").read_text(encoding="utf-8"))
    assert not wanted - set(locked), sorted(wanted - set(locked))
    assert int(locked["tokenizers"].split(".")[0]) < 1


def test_the_gpu_lock_keeps_the_cuda_12_8_pytorch() -> None:
    locked = _names((PYPROJECT.parent / "requirements-gpu.lock").read_text(encoding="utf-8"))
    assert locked["torch"].endswith("+cu128") and locked["torchvision"].endswith("+cu128")
