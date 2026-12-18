"""A local text encoder file picked on the LLM / VLM / Text Encoder node ("HF Repo / Local Path"), handed to the model
backend as ``local_text_encoder_path`` so training and the node itself read it instead of downloading the default."""

from __future__ import annotations

from pathlib import Path
from typing import Any

PARAM = "local_text_encoder_path"


def local_file(raw: Any, workspace: Path) -> Path | None:
    """The ``.safetensors`` file a node points at, when it is one on this machine (a Hub id or a folder is not)."""
    value = str(raw or "").strip()
    if not value.lower().endswith(".safetensors"):
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = workspace.parent / path
    return path if path.is_file() else None


def with_local_text_encoder(params: dict[str, Any], raw: Any, workspace: Path) -> dict[str, Any]:
    path = local_file(raw, workspace)
    return {**params, PARAM: str(path)} if path else params


def training_text_encoder_params(plan, params: dict[str, Any], workspace: Path) -> dict[str, Any]:
    """The local file of the text encoder that feeds the backbone (directly or through a cache), if it names one."""
    incoming: dict[str, list[str]] = {}
    for edge in plan.edges:
        incoming.setdefault(edge.target, []).append(edge.source)
    pending = [node.id for node in plan.nodes_by_id.values() if node.type == "dit_model"]
    seen: set[str] = set()
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        node = plan.nodes_by_id.get(key)
        if node and node.type == "text_encoder" and not node.bypassed:
            found = with_local_text_encoder(params, node.params.get("model_repo_or_path"), workspace)
            if found is not params:
                return found
        pending.extend(incoming.get(key, ()))
    return params


def text_encoder_file(params: dict[str, Any], download) -> Path:
    """The local file when one was picked, else the downloaded default (``download()``)."""
    local = str(params.get(PARAM) or "").strip()
    if local:
        path = Path(local)
        if not path.is_file():
            raise RuntimeError(f"Text encoder file not found: {path}")
        return path
    return download()
