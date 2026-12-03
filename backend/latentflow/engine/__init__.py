"""Training and data engines.

The public names load on first use: importing one engine module (for example the data pipeline) must not pull
in the runner, which itself depends on the execution package that uses those modules.
"""

from __future__ import annotations

from typing import Any

_LAZY = {"detect_hardware": "gpu", "get_live_system_stats": "gpu", "TrainingManager": "runner"}

__all__ = list(_LAZY)


def __getattr__(name: str) -> Any:
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f"{__name__}.{_LAZY[name]}"), name)
