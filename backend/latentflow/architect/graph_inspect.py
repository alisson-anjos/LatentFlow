"""Static real-time graph -> ArchitectureBlueprint resolver for the Live Visualizer & Side-by-Side Comparator."""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Any

from .blueprint import (
    ArchitectureBlueprint,
    BlockStackSpec,
    InputStemSpec,
    OutputHeadSpec,
    inspect_blueprint,
)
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


def resolve_graph_blueprints(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Statically evaluate all Model Architect chains in a canvas graph (<2ms, zero GPU) for live UI visualization."""
    return inspect_graph(nodes, edges)["architectures"]


def inspect_graph(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """``architectures`` as in ``resolve_graph_blueprints``, and ``issues``: nodes whose architecture could not be read."""
    arch_types = {"arch_clone", "arch_input_stem", "arch_block_stack", "arch_output_head", "arch_compile"}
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
            modality = str(p.get("modality") or "image_dit")
            stem = InputStemSpec(
                stem_type=str(p.get("stem_type") or "patch_embed_2d"),
                in_channels=int(p.get("in_channels") or 16),
                guide_channels=int(p.get("guide_channels") or 0),
                patch_size=int(p.get("patch_size") or 2),
                temporal_patch_size=int(p.get("temporal_patch_size") or 1),
                audio_channels=int(p.get("audio_channels") or 16),
                audio_patch_size=int(p.get("audio_patch_size") or 2),
                sample_audio_len=int(p.get("sample_audio_len") or 64),
                vocab_size=int(p.get("vocab_size") or 32768),
                hidden_size=int(p.get("hidden_size") or 512),
                cond_dim=int(p.get("cond_dim") or 0),
                pos_encoding=str(p.get("pos_encoding") or "rope_2d"),
                sample_height=int(p.get("sample_height") or 32),
                sample_width=int(p.get("sample_width") or 32),
                sample_frames=int(p.get("sample_frames") or 1),
                frozen=bool(p.get("frozen", False)),
            )
            default_head = {
                "image_dit": OutputHeadSpec(head_type="unpatchify_2d", out_channels=stem.in_channels, patch_size=stem.patch_size, objective="flow_matching"),
                "video_dit": OutputHeadSpec(head_type="unpatchify_3d", out_channels=stem.in_channels, patch_size=stem.patch_size, temporal_patch_size=stem.temporal_patch_size, objective="flow_matching"),
                "omni_av_dit": OutputHeadSpec(head_type="unpatchify_3d", out_channels=stem.in_channels, audio_channels=stem.audio_channels, patch_size=stem.patch_size, temporal_patch_size=stem.temporal_patch_size, audio_patch_size=stem.audio_patch_size, objective="flow_matching"),
                "audio_dit": OutputHeadSpec(head_type="unpatchify_1d", out_channels=stem.in_channels, audio_patch_size=stem.audio_patch_size, objective="flow_matching"),
                "llm": OutputHeadSpec(head_type="lm_head", vocab_size=stem.vocab_size, objective="next_token_ce"),
                "unet": OutputHeadSpec(head_type="conv_out_2d", out_channels=stem.in_channels, objective="epsilon"),
                "vae": OutputHeadSpec(head_type="conv_out_2d", out_channels=stem.in_channels, objective="reconstruction_l1_mse"),
            }.get(modality, OutputHeadSpec())
            bps[nid] = ArchitectureBlueprint(
                name=str(p.get("name") or "MyScratchModel"),
                source_preset="from_scratch",
                modality=modality,
                stem=stem,
                stacks=[],
                head=default_head,
            )
        elif ntype == "arch_block_stack":
            parent_id = next((src for src in incoming[nid] if src in bps), None)
            if not parent_id:
                continue
            bp = bps[parent_id].model_copy(deep=True)
            inherited_h = bp.stacks[-1].hidden_size if bp.stacks else bp.stem.hidden_size
            hidden = int(p.get("hidden_size") or 0) or inherited_h
            stack = BlockStackSpec(
                name=str(p.get("stack_name") or "main_blocks"),
                block_type=str(p.get("block_type") or "dit_block"),
                num_layers=int(p.get("num_layers") or 8),
                hidden_size=hidden,
                num_heads=int(p.get("num_heads") or 8),
                num_kv_heads=int(p.get("num_kv_heads") or 8),
                attention_type=str(p.get("attention_type") or "mha"),
                ffn_type=str(p.get("ffn_type") or "swiglu"),
                mlp_ratio=float(p.get("mlp_ratio") or 4.0),
                num_experts=int(p.get("num_experts") or 8),
                top_k=int(p.get("top_k") or 2),
                shared_expert=bool(p.get("shared_expert", True)),
                norm_type=str(p.get("norm_type") or "rmsnorm"),
                qk_norm=bool(p.get("qk_norm", True)),
                modulation=str(p.get("modulation") or "adaln_zero"),
                hybrid_full_every=int(p.get("hybrid_full_every") or 4),
                frozen=bool(p.get("frozen", False)),
                zero_init_residual=bool(p.get("zero_init_residual", False)),
            )
            if parent_id in sources:
                sources[nid] = {**sources[parent_id], "edited": True}
            if str(p.get("stack_mode") or "append") == "replace_all":
                bp.stacks = [stack]
            else:
                bp.stacks.append(stack)
            bps[nid] = bp
        elif ntype == "arch_output_head":
            parent_id = next((src for src in incoming[nid] if src in bps), None)
            if not parent_id:
                continue
            bp = bps[parent_id].model_copy(deep=True)
            bp.head = OutputHeadSpec(
                head_type=str(p.get("head_type") or bp.head.head_type),
                out_channels=int(p.get("out_channels") or bp.head.out_channels),
                audio_channels=int(p.get("audio_channels") or bp.head.audio_channels),
                patch_size=int(p.get("patch_size") or bp.head.patch_size),
                temporal_patch_size=int(p.get("temporal_patch_size") or bp.head.temporal_patch_size),
                audio_patch_size=int(p.get("audio_patch_size") or bp.head.audio_patch_size),
                vocab_size=int(p.get("vocab_size") or bp.head.vocab_size),
                objective=str(p.get("objective") or bp.head.objective),
                frozen=bool(p.get("frozen", False)),
            )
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
        entry = {"node_id": nid, "blueprint": bp.model_dump(), "summary": inspect_blueprint(bp)}
        if nid in sources:
            entry["source_file"] = sources[nid]
        results.append(entry)
    return {"architectures": results, "issues": issues}
