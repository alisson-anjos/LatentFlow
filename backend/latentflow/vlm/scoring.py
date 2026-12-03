"""Turning a model's reply into a 0-10 score."""

from __future__ import annotations

import re

SCORING_REQUEST = "Answer on the first line with exactly 'Score: N' where N is a number from 0 to 10, then one short reason."

_LABELLED = re.compile(r"score\W{0,5}(\d+(?:\.\d+)?)", re.IGNORECASE)
_BARE = re.compile(r"^\W*(\d+(?:\.\d+)?)\s*(?:/\s*10)?\b")


def parse_score(reply: str) -> float | None:
    found = _LABELLED.search(reply) or _BARE.search(reply.strip())
    if not found:
        return None
    value = float(found.group(1))
    return value if 0.0 <= value <= 10.0 else None
