"""Static real-time graph -> ArchitectureBlueprint resolver for the Live Visualizer & Side-by-Side Comparator."""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Any

from .assembly import apply_head, apply_stack, build_stem
from .blueprint import ArchitectureBlueprint, inspect_blueprint
from .presets import CLONE_PRESET_NAMES, clone_preset_blueprint, describe_safetensors, infer_blueprint_from_safetensors

_PROJECT_ROOT = Path(__file__).resolve().parents[3]  # the folder that holds workspace/


def resolve_checkpoint_path(raw: str, project_root: Path = _PROJECT_ROOT) -> Path | None:
    """Same rule as running the node (``ExecutionContext.resolve_path``): a relative path as given, then from the project root."""
    text = str(raw or "").strip()
    if not text:
        return None
    p = Path(text).expanduser()
    for candidate in ([p] if p.is_absolute() else [p, project_root / p]):
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=32)
def _inferred(path: str, mtime_ns: int, size: int, scale: str) -> tuple[str, dict[str, Any]]:
    # keyed on the file's modification time and size: the canvas asks again on every edit
    from .module_tree import checkpoint_structure

    return (infer_blueprint_from_safetensors(path, scale=scale).model_dump_json(),
            {**describe_safetensors(path), "structure": checkpoint_structure(path)})


def clone_from_file(raw: str, scale: str, project_root: Path = _PROJECT_ROOT) -> tuple[ArchitectureBlueprint, dict[str, Any]]:
    """The blueprint inferred from a checkpoint header, and what the file really holds (``describe_safetensors``)."""
    path = resolve_checkpoint_path(raw, project_root)
    if path is None:
        raise FileNotFoundError(f"safetensors file not found: '{raw}'")
    stat = path.stat()
    blueprint, source = _inferred(str(path), stat.st_mtime_ns, stat.st_size, scale)
    return ArchitectureBlueprint.model_validate_json(blueprint), dict(source)


def list_preset_summaries(scale: str = "full") -> list[dict[str, Any]]:
    """Return every built-in clone preset with full ArchitectureBlueprint + static summary for the Comparator UI."""
    out: list[dict[str, Any]] = []
    for name in CLONE_PRESET_NAMES:
        bp = clone_preset_blueprint(name, scale=scale)
        out.append({
            "preset": name,
            "scale": scale,
            "blueprint": bp.model_dump(),
            "summary": inspect_blueprint(bp),
        })
    return out


@lru_cache(maxsize=64)
def _live_counts(serialized: str) -> dict[str, int | float]:
    """Count the compiled modules without allocating weights. Bound work for large MoE presets."""
    import torch
    from .modules import CompiledArchitecture, SparseMoEFFN

    bp = ArchitectureBlueprint.model_validate_json(serialized)
    if bp.modality == "world_model" or not bp.stacks:
        return {}
    if bp.total_layers() > 128 or sum(s.num_experts * s.num_layers for s in bp.stacks if s.ffn_type == "moe") > 256:
        return {}
    with torch.device("meta"):
        model = CompiledArchitecture(bp)
    counts = model.exact_param_counts()
    inactive = sum((m.num_experts - m.top_k) * sum(p.numel() for p in m.experts[0].parameters())
                   for m in model.modules() if isinstance(m, SparseMoEFFN))
    active = counts["total_params"] - inactive
    frozen = counts["total_params"] - counts["trainable_params"]
    return {**counts, "active_params": active, "active_params_m": round(active / 1e6, 2),
            "frozen_params": frozen, "frozen_params_m": round(frozen / 1e6, 2)}


def resolve_graph_blueprints(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Statically evaluate all Model Architect chains in a canvas graph (zero GPU) for live UI visualization."""
    return inspect_graph(nodes, edges)["architectures"]


def inspect_graph(nodes: list[dict[str, Any]], edges: list[dict[str, Any]], *, live: bool = False) -> dict[str, list[dict[str, Any]]]:
    """``architectures`` as in ``resolve_graph_blueprints``, and ``issues``: nodes whose architecture could not be read."""
    arch_types = {"arch_clone", "arch_input_stem", "arch_block_stack", "arch_output_head", "arch_compile"}
    if any(n.get("bypassed") for n in nodes):
        from latentflow.core import GraphCompiler, GraphPayload
        graph = GraphPayload(nodes=nodes, edges=[
            {"id": e.get("id", str(i)), "source": e["source"], "target": e["target"],
             "source_handle": e.get("source_handle", e.get("sourceHandle", "arch")),
             "target_handle": e.get("target_handle", e.get("targetHandle", "arch"))}
            for i, e in enumerate(edges)
        ])
        active = GraphCompiler.strip_bypassed(graph)
        edges = [edge.model_dump() for edge in active.edges]
    by_id = {str(n.get("id")): n for n in nodes if str(n.get("type")) in arch_types and not n.get("bypassed")}
    issues: list[dict[str, str]] = []
    if not by_id:
        return {"architectures": [], "issues": issues}

    incoming: dict[str, list[str]] = {nid: [] for nid in by_id}
    outgoing: dict[str, list[str]] = {nid: [] for nid in by_id}
    indeg: dict[str, int] = {nid: 0 for nid in by_id}

    for e in edges:
        src = str(e.get("source"))
        tgt = str(e.get("target"))
        if src in by_id and tgt in by_id:
            incoming[tgt].append(src)
            outgoing[src].append(tgt)
            indeg[tgt] += 1

    q = deque([nid for nid, deg in indeg.items() if deg == 0])
    order: list[str] = []
    while q:
        cur = q.popleft()
        order.append(cur)
        for nxt in outgoing[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)

    bps: dict[str, ArchitectureBlueprint] = {}
    sources: dict[str, dict[str, Any]] = {}  # node id -> the checkpoint file its architecture was inferred from
    for nid in order:
        node = by_id[nid]
        ntype = str(node.get("type"))
        p = dict(node.get("params") or {})

        if ntype == "arch_clone":
            scale = str(p.get("scale") or "micro (~25M)")
            if str(p.get("source_mode") or "built_in_preset") == "safetensors_file":
                try:
                    bp, sources[nid] = clone_from_file(str(p.get("safetensors_path") or ""), scale)
                except Exception as exc:  # a missing or unreadable file: no architecture, never a stand-in preset
                    issues.append({"node_id": nid, "message": f"Clone Existing Architecture: {exc}"})
                    continue
            else:
                bp = clone_preset_blueprint(str(p.get("preset") or CLONE_PRESET_NAMES[0]), scale=scale)
            custom = str(p.get("name") or "").strip()
            if custom:
                bp.name = custom
            bps[nid] = bp
        elif ntype == "arch_input_stem":
            bps[nid] = build_stem(p)
        elif ntype in ("arch_block_stack", "arch_output_head"):
            parent_id = next((src for src in incoming[nid] if src in bps), None)
            if not parent_id:
                continue
            bp = bps[parent_id].model_copy(deep=True)
            try:
                if ntype == "arch_block_stack":
                    apply_stack(bp, p)
                else:
                    apply_head(bp, p)
            except (ValueError, RuntimeError) as exc:
                issues.append({"node_id": nid, "message": str(exc)})
                continue
            if parent_id in sources:
                sources[nid] = {**sources[parent_id], "edited": True}
            bps[nid] = bp
        elif ntype == "arch_compile":
            parent_id = next((src for src in incoming[nid] if src in bps), None)
            if parent_id:
                bps[nid] = bps[parent_id].model_copy(deep=True)
                if parent_id in sources:
                    sources[nid] = sources[parent_id]

    # Return terminal (leaf) blueprints first so the visualizer focuses on the final assembled model
    leaves = [nid for nid in order if nid in bps and not any(nxt in bps for nxt in outgoing[nid])]
    if not leaves:
        leaves = [nid for nid in order if nid in bps]

    results: list[dict[str, Any]] = []
    for nid in leaves:
        bp = bps[nid]
        summary = inspect_blueprint(bp)
        if live:
            try:
                counts = _live_counts(bp.model_dump_json())
            except (RuntimeError, ValueError, AssertionError) as exc:
                issues.append({"node_id": nid, "message": str(exc)})
                counts = {}
            if counts:
                trainable = counts["trainable_params"]
                frozen = counts["frozen_params"]
                summary["est_vram_train_gb"] = round((trainable * 16 + frozen * 2) / 1024**3 + .8, 2)
                summary["est_vram_infer_gb"] = round(counts["total_params"] * 2 / 1024**3 + .3, 2)
            summary.update(counts)
            summary["exact_count"] = bool(counts) or bp.modality == "world_model"
        entry = {"node_id": nid, "blueprint": bp.model_dump(), "summary": summary}
        if live:
            # Follow the same parent as assembly. A replace_all stack hides earlier stacks.
            parts = {}
            cursor = nid
            index = len(bp.stacks) - 1
            while cursor in bps:
                kind = by_id[cursor]["type"]
                if kind == "arch_input_stem":
                    parts[cursor] = "stem"
                elif kind == "arch_output_head":
                    parts.setdefault(cursor, "head")
                elif kind == "arch_block_stack" and index >= 0:
                    parts[cursor] = f"stack:{index}"
                    index -= 1
                elif kind == "arch_clone":
                    parts[cursor] = ""
                parent = next((src for src in incoming[cursor] if src in bps), None)
                if parent is None:
                    break
                cursor = parent
            parts.setdefault(nid, "")
            entry["parts"] = parts
        if nid in sources:
            entry["source_file"] = sources[nid]
        results.append(entry)
    return {"architectures": results, "issues": issues}
