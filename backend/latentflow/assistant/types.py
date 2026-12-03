"""The shapes shared by providers, tools and the conversation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class AssistantError(RuntimeError):
    """A problem the person can act on: the message says what to do."""


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "args": self.args}


@dataclass
class Reply:
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema: dict[str, Any]
