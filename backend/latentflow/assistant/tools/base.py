"""A tool and how it is run: errors become results the model can read and explain."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from latentflow.assistant.types import ToolSpec

LIMIT = 14000


class Pictured(str):
    """A tool result that comes with pictures (data URLs) for the model, and the person, to look at."""

    images: list[str]

    def __new__(cls, text: str, images: list[str]) -> "Pictured":
        made = super().__new__(cls, text)
        made.images = images
        return made


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    properties: dict[str, Any]
    run: Callable[..., Awaitable[Any]]
    required: tuple[str, ...] = ()
    action: bool = False  # changes something: needs the person's approval
    #: a dry run of an action: raises when it could only fail, so the person is never asked to approve that
    check: Callable[..., Awaitable[None]] | None = None
    canvas: bool = False  # the action only changes workflow tabs

    def needs_approval(self, mode: str) -> bool:
        return self.action and not (mode == "all" or (mode == "canvas" and self.canvas))

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description,
                        {"type": "object", "properties": self.properties, "required": list(self.required)})


def _bad_arguments(tool: Tool | None, name: str, args: dict[str, Any]) -> str | None:
    if tool is None:
        return f"Error: there is no tool called '{name}'."
    if "_unreadable" in args:
        return f"Error: the arguments were not valid JSON: {args['_unreadable']}"
    missing = [key for key in tool.required if key not in args]
    return f"Error: missing arguments: {', '.join(missing)}." if missing else None


async def rejection(tool: Tool | None, name: str, args: dict[str, Any]) -> str | None:
    """Why an action could not work, found without doing it; None when it is worth asking the person."""
    problem = _bad_arguments(tool, name, args)
    if problem or tool is None or tool.check is None:
        return problem
    try:
        await tool.check(**{k: v for k, v in args.items() if k in tool.properties})
    except Exception as exc:
        return f"Error: {exc}"[:LIMIT]
    return None


async def run_tool(tool: Tool | None, name: str, args: dict[str, Any]) -> str:
    problem = _bad_arguments(tool, name, args)
    if problem:
        return problem
    try:
        result = await tool.run(**{k: v for k, v in args.items() if k in tool.properties})
    except Exception as exc:  # the model explains it to the person
        return f"Error: {exc}"[:LIMIT]
    if isinstance(result, Pictured):
        return result
    text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
    return text if len(text) <= LIMIT else text[:LIMIT] + "\n…(cut: ask for something narrower)"


def text(description: str) -> dict[str, str]:
    return {"type": "string", "description": description}
