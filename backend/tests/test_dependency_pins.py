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
