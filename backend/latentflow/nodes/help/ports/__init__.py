"""What flows through every input and output of every node, for the port tooltips and the documentation.

Each module holds ``PORTS = {node_type: {"inputs": {port id: text}, "outputs": {port id: text}}}``. A text says what
this port does on this node and what to connect to it, not only its type. Whether an input is required is shown
beside the text, so it is not repeated. Ports without a text here keep the one of their type
(``latentflow.core.port_help``). Translations: ``frontend/src/i18n/locales/tooltips_<language>.json``.
"""

from __future__ import annotations

from latentflow.core.types import PortSpec
from latentflow.nodes.help.ports import architect, data, images, language, models, streams, training

SOURCES = (data, images, streams, models, architect, training, language)


def port_texts() -> dict[str, dict[str, dict[str, str]]]:
    return {node_type: entry for module in SOURCES for node_type, entry in module.PORTS.items()}


def with_texts(ports: list[PortSpec], texts: dict[str, str]) -> list[PortSpec]:
    """Copies, because some nodes share one PortSpec whose meaning depends on the node."""
    return [port.model_copy(update={"description": texts[port.id]}) if port.id in texts else port for port in ports]
