"""Assembling the system prompt: fixed sections, then the generated catalogue, then the current situation."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from latentflow.assistant.prompt.catalogue import catalogue

SECTIONS = ("role", "expertise", "architect", "working", "workflows", "errors", "experiments", "research", "safety", "style")
_FOLDER = Path(__file__).parent / "sections"


def section(name: str) -> str:
    return (_FOLDER / f"{name}.md").read_text(encoding="utf-8").strip()


def situation(context: dict[str, Any]) -> str:
    lines = [f"- Date: {date.today().isoformat()}"]
    if context.get("tab_id"):
        lines.append(f"- The person is looking at tab '{context.get('tab_name') or context['tab_id']}' (tab_id {context['tab_id']}).")
    if context.get("locale"):
        lines.append(f"- Interface language: {context['locale']}.")
    lines.append(f"- Research tools (papers, web): {'enabled' if context.get('research') else 'disabled in the assistant settings'}.")
    lines.append(
        "- Hugging Face MCP (huggingface__hf_whoami, huggingface__hf_fs, huggingface__hub_repo_details): "
        + (
            "enabled — use these tools to check the person's Hugging Face account/repos and inspect their datasets or models, "
            "then configure `dataset_loader` with `source_type='huggingface'` and `source_uri='<owner>/<dataset>'`."
            if context.get("hf_mcp", True)
            else "disabled in the assistant settings."
        )
    )
    lines.append("- Looking at pictures: " + ("enabled (view_data, view_samples)." if context.get("vision") else
                 "disabled; if seeing the data or samples would help, say it can be switched on in the assistant settings."))
    return "## Right now\n" + "\n".join(lines)


def build_prompt(context: dict[str, Any]) -> str:
    return "\n\n".join([*(section(name) for name in SECTIONS), catalogue(), situation(context)])
