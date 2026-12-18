"""The GitHub Release of a tag takes its notes from that version's CHANGELOG.md section."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("release_notes", ROOT / "scripts" / "release_notes.py")
release_notes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release_notes)

TEXT = """# Changelog

## [Unreleased]

- next

## [1.0.10] - 2026-12-18

- ten

## [1.0.1] - 2026-12-01

- one

---
"""


def test_the_section_of_a_tag_and_nothing_else() -> None:
    assert release_notes.section(TEXT, "v1.0.10") == "- ten"
    assert release_notes.section(TEXT, "1.0.1") == "- one"  # not confused with 1.0.10


def test_a_version_without_notes_is_refused() -> None:
    with pytest.raises(SystemExit):
        release_notes.section(TEXT, "v9.9.9")


def test_the_latest_release_of_the_real_changelog_has_notes() -> None:
    assert release_notes.section(release_notes.CHANGELOG.read_text(encoding="utf-8"), "v1.0.44")
