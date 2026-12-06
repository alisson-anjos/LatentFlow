"""Tells, before anything runs, which parts of a workflow have no implementation yet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from latentflow.core.arch_specs import TEXT_ENCODER_SPECS, VAE_SPECS
from latentflow.core.types import GraphNode
from latentflow.engine.training_gate import training_block_reason
from latentflow.execution import implemented_node_types
from latentflow.models.plugin_registry import find_model_plugin
from latentflow.training.backends import FAMILIES

#: node types executed by their own engines rather than by the graph pass
OWN_ENGINE = {"trainer_engine", "platos_key"}
PRESETS = (("vae_encoder", "vae_type", VAE_SPECS), ("vae_decoder", "vae_type", VAE_SPECS), ("text_encoder", "encoder_arch", TEXT_ENCODER_SPECS))


def _preset_implemented(spec: dict[str, Any]) -> bool:
    if spec["family"] in FAMILIES:
        return True
    return any((p := find_model_plugin(arch)) is not None and p.family in FAMILIES for arch in spec.get("compatible_with", ()))


def missing_parts(nodes: list[GraphNode]) -> list[str]:
    types = {n.type for n in nodes}
    problems = [f"node '{t}' is not implemented" for t in sorted(types - implemented_node_types() - OWN_ENGINE)]
    # Plato's Key reads its encoders by repository name, so presets there are only labels
    if "platos_key" not in types:
        for node in nodes:
            for node_type, param, table in PRESETS:
                spec = table.get(str(node.params.get(param, ""))) if node.type == node_type else None
                if spec and not _preset_implemented(spec):
                    problems.append(f"{spec['family']} {node_type.replace('_', ' ')} is not implemented")
            if node.type == "dit_model":
                plugin = find_model_plugin(str(node.params.get("architecture", "")))
                if plugin and plugin.family not in FAMILIES:
                    problems.append(f"{plugin.arch_key} backbone is not implemented")
            if node.type == "vlm_critic" and str(node.params.get("role", "auto_captioner")) not in ("auto_captioner", "dataset_curator", "rl_reward_judge"):
                problems.append(f"VLM role '{node.params.get('role')}' is not implemented")
    blocked = training_block_reason(nodes)
    if blocked and not problems:
        problems.append(blocked)
    return sorted(set(problems))


def _missing_folders(nodes: list[GraphNode]) -> list[str]:
    """Local dataset folders a workflow points at that do not exist on this machine yet."""
    root = Path(__file__).resolve().parents[3]
    wanted = [str(n.params.get("source_uri", "")) for n in nodes
              if n.type == "dataset_loader" and n.params.get("source_type") == "local_folder"]
    return [w for w in wanted if w and not (Path(w).expanduser() if Path(w).is_absolute() else root / w).exists()]


def model_tags(nodes: list[GraphNode]) -> list[str]:
    """The base models a workflow is built for, read from its Generative Backbones; none for generic workflows."""
    plugins = (find_model_plugin(str(n.params.get("architecture", ""))) for n in nodes if n.type == "dit_model")
    return sorted({p.arch_key for p in plugins if p})


def annotate_template(template: dict[str, Any]) -> dict[str, Any]:
    nodes = [GraphNode(id=n["id"], type=n["type"], params=n.get("params", {})) for n in template.get("nodes", [])]
    problems = missing_parts(nodes)
    needs = []
    if any(n.type == "vlm_critic" and str(n.params.get("provider", "local_native")) not in ("local_native", "local_transformers") for n in nodes):
        needs.append("a running VLM server")
    if any(n.type == "platos_key" for n in nodes):
        needs.append("downloading both text encoders (tens of GB)")
    needs += [f"your dataset in {path}" for path in _missing_folders(nodes)]
    if any(n.type == "model_file" for n in nodes):
        needs.append("your model file(s)")
    return {**template, "model_tags": model_tags(nodes), "availability": {"runnable": not problems, "missing": problems, "needs": needs}}
