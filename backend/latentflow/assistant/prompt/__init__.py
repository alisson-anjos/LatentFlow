"""What the assistant knows: written sections plus a catalogue read from the code, so it never goes stale."""

from latentflow.assistant.prompt.template import build_prompt

__all__ = ["build_prompt"]
