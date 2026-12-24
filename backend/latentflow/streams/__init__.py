"""Nodes that work on whole item streams: dataset operations, captions, video trims, sheets and generators.

``base`` holds the registry; every other module is one family. Registering a stream node creates its graph node
and executor.
"""

from latentflow.streams.base import STREAMS, StreamNode
from latentflow.streams import captions, dataset, drawing, generate, melt, sheets, video, neural  # noqa: F401  (registration)

__all__ = ["STREAMS", "StreamNode"]
