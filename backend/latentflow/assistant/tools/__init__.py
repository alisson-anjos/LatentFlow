"""What the assistant can do. A tool marked ``action`` changes something and waits for the person's approval."""

from __future__ import annotations

from typing import Any

from latentflow.assistant.tools.base import Tool, rejection, run_tool
from latentflow.assistant.tools.external import external_tools
from latentflow.assistant.tools.files import FILE_TOOLS
from latentflow.assistant.tools.guides import GUIDE_TOOLS
from latentflow.assistant.tools.inspect import inspect_tools
from latentflow.assistant.tools.pictures import picture_tools
from latentflow.assistant.tools.research import research_tools
from latentflow.assistant.tools.runs import RUN_TOOLS
from latentflow.assistant.tools.workflows import WORKFLOW_TOOLS


async def available_tools(settings: dict[str, Any]) -> dict[str, Tool]:
    tools = [*WORKFLOW_TOOLS, *inspect_tools(settings), *FILE_TOOLS, *GUIDE_TOOLS, *RUN_TOOLS, *picture_tools(settings), *research_tools(settings), *await external_tools(settings)]
    return {t.name: t for t in tools}


__all__ = ["Tool", "available_tools", "rejection", "run_tool"]
