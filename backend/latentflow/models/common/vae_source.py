"""Resolve a local VAE override consistently for training and individual graph nodes."""

import re
from pathlib import Path
from typing import Any


def with_local_vae(params: dict[str, Any], raw: str | None, workspace: Path) -> dict[str, Any]:
    value = str(raw or "").strip()
    if not value:
        return params
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = workspace.parent / path
    if not path.exists() and re.fullmatch(r"[\w.-]+/[\w.-]+", value) and path.suffix.lower() != ".safetensors":
        # A Hub identifier is not a local override.
        return params
    return {**params, "sampling_vae_path": str(path)}


def training_vae_params(plan, params: dict[str, Any], workspace: Path) -> dict[str, Any]:
    """Only the upstream VAE on the backbone's latent input can supply training pixels."""
    incoming: dict[str, list[str]] = {}
    pending = []
    for edge in plan.edges:
        incoming.setdefault(edge.target, []).append(edge.source)
        node = plan.nodes_by_id.get(edge.target)
        if node and node.type == "dit_model" and edge.target_handle == "latent":
            pending.append(edge.source)
    seen = set()
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        node = plan.nodes_by_id.get(key)
        if node and node.type == "vae_encoder" and not node.bypassed:
            return with_local_vae(params, node.params.get("vae_repo_or_path"), workspace)
        pending.extend(incoming.get(key, ()))
    return params
