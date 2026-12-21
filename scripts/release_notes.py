"""Print the CHANGELOG.md section of one version, for its GitHub Release.

    python scripts/release_notes.py v1.0.44 > notes.md

Exits with an error when the version has no section, so a tag is never released with empty notes.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"


def section(text: str, version: str) -> str:
    """The lines under ``## [version]`` up to the next ``## [`` heading or ``---`` rule."""
    version = version.removeprefix("v")
    lines = text.splitlines()
    heading = re.compile(rf"^## \[{re.escape(version)}\](\s|$)")
    start = next((i for i, line in enumerate(lines) if heading.match(line)), None)
    if start is None:
        raise SystemExit(f"CHANGELOG.md has no section for {version}.")
    body = []
    for line in lines[start + 1:]:
        if line.startswith("## [") or line.strip() == "---":
            break
        body.append(line)
    notes = "\n".join(body).strip()
    if not notes:
        raise SystemExit(f"The CHANGELOG.md section of {version} is empty.")
    return notes


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: release_notes.py <version or tag>")
    print(section(CHANGELOG.read_text(encoding="utf-8"), sys.argv[1]))
