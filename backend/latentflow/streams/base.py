"""What a stream node is: lists of dataset items in, lists of dataset items out."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

from latentflow.core.types import ParamSpec, PortType

if TYPE_CHECKING:  # the data pipeline imports the transforms, which must not import this back
    from latentflow.engine.data_pipeline import Item


@dataclass(frozen=True)
class Port:
    id: str
    label: str
    kind: PortType = PortType.MEDIA_BATCH
    required: bool = True


@dataclass
class StreamContext:
    workspace: Path
    progress: Callable[[int, int], None] = lambda done, total: None
    should_stop: Callable[[], bool] = lambda: False

    def folder(self, node_type: str, key: str) -> Path:
        """Where a node writes the files it creates; the same inputs and settings reuse the same folder."""
        target = self.workspace / "cache" / node_type / hashlib.sha1(key.encode()).hexdigest()[:12]
        target.mkdir(parents=True, exist_ok=True)
        return target


class StreamNode:
    name: str
    title: str
    description: str
    category: str = "Dataset"
    icon: str = "layers"
    accent: str = "#22d3ee"
    params: Sequence[ParamSpec] = ()
    adds: str = ""  # "guide" or "reference" when the node attaches one to every item, so the UI can tell where it comes from
    inputs: Sequence[Port] = (Port("media", "Media Stream"),)
    outputs: Sequence[Port] = (Port("media", "Media Stream"), Port("text", "Prompts", PortType.TEXT_BATCH, False))

    def run(self, streams: dict[str, list["Item"]], p: dict[str, Any], ctx: StreamContext) -> tuple[dict[str, list["Item"]], str]:
        """Returns the items of every output port and a one line report."""
        raise NotImplementedError


def both(items: list["Item"]) -> dict[str, list["Item"]]:
    return {"media": items, "text": items}


STREAMS: dict[str, StreamNode] = {}


def stream_node(cls: type[StreamNode]) -> type[StreamNode]:
    if cls.name in STREAMS:
        raise ValueError(f"Stream node '{cls.name}' is registered twice.")
    STREAMS[cls.name] = cls()
    return cls
