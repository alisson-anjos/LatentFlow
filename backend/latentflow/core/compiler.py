from __future__ import annotations

import re

from collections import defaultdict, deque
from .arch_specs import (
    resolve_dit_spec,
    resolve_text_encoder_spec,
    resolve_vae_spec,
)
from .registry import NodeRegistry
from .loss_parser import compile_loss_expression, LossExpressionError
from .types import (
    CompiledPlan,
    GraphEdge,
    GraphNode,
    GraphPayload,
    ValidationIssue,
    ValidationResult,
)


def uses_local_transformer_file(node: GraphNode) -> bool:
    return (
        node.type == "dit_model" and node.params.get("model_source") == "local_safetensors_or_folder"
        and str(node.params.get("local_model_path") or "").strip().lower().endswith(".safetensors")
    )


def training_upstream(graph: GraphPayload) -> set[str] | None:
    """Ids of every node with a cable path into a Trainer Engine (the trainers included); None without a trainer."""
    trainers = [n.id for n in graph.nodes if n.type == "trainer_engine" and not n.bypassed]
    if not trainers:
        return None
    feeders: dict[str, list[str]] = defaultdict(list)
    for edge in graph.edges:
        feeders[edge.target].append(edge.source)
    seen, stack = set(trainers), list(trainers)
    while stack:
        for source in feeders.get(stack.pop(), []):
            if source not in seen:
                seen.add(source)
                stack.append(source)
    return seen


DATA_PORTS = frozenset({"DATASET", "MEDIA_BATCH", "GUIDE_BATCH", "TEXT_BATCH"})


def training_component(graph: GraphPayload) -> set[str]:
    """Ids of the nodes joined to a Trainer Engine by cables in either direction (feeders, monitors, samplers)."""
    trainers = [n.id for n in graph.nodes if n.type == "trainer_engine" and not n.bypassed]
    links: dict[str, list[str]] = defaultdict(list)
    for edge in graph.edges:
        links[edge.source].append(edge.target)
        links[edge.target].append(edge.source)
    seen, stack = set(trainers), list(trainers)
    while stack:
        for other in links.get(stack.pop(), []):
            if other not in seen:
                seen.add(other)
                stack.append(other)
    return seen


def is_sampler_backbone(node_id: str, nodes: dict[str, GraphNode], edges: list[GraphEdge]) -> bool:
    """A standalone backbone that supplies a model to samplers rather than a prediction."""
    outputs = [edge for edge in edges if edge.source == node_id]
    return bool(outputs) and all(
        edge.source_handle == "model" and edge.target_handle == "model"
        and edge.target in nodes and nodes[edge.target].type == "sample_generator"
        for edge in outputs
    )


#: MiniMax-H3 Video samples with a video flow shift of 12, so most denoising steps (where motion and layout are
#: decided) sit at high noise; a training shift far below that rarely visits them
H3_VIDEO_FLOW_SHIFT = 12.0


def _h3_video_flow_shift_issues(graph: GraphPayload, feeds: set[str]) -> list[ValidationIssue]:
    """A warning when an H3 Video training samples its timesteps with a flow shift far below the model's 12."""
    active = [n for n in graph.nodes if not n.bypassed]
    if not any(n.type == "dit_model" and "H3-Video" in str(n.params.get("architecture", "")) for n in active):
        return []
    schedulers = [n for n in active if n.type == "noise_scheduler" and n.id in feeds]
    hint = (f"MiniMax-H3 Video samples with a flow shift of {H3_VIDEO_FLOW_SHIFT:g}: most of its steps are at high "
            "noise, where motion and layout are decided.")
    if not schedulers:
        return [ValidationIssue(
            level="warning", code="h3_video_flow_shift",
            message=f"{hint} Without a Noise Scheduler the training uses a flow shift of 1 and rarely visits those "
                    f"steps. Add a Noise Scheduler (logit_normal, Resolution Flow Shift {H3_VIDEO_FLOW_SHIFT:g}).")]
    issues = []
    for node in schedulers:
        try:
            shift = float(node.params.get("flow_shift", 1.0) or 1.0)
        except (TypeError, ValueError):
            continue
        if shift < 4.0:
            issues.append(ValidationIssue(
                level="warning", node_id=node.id, code="h3_video_flow_shift",
                message=f"{hint} This Noise Scheduler uses {shift:g}, so the LoRA rarely trains those steps and "
                        f"needs a high strength to show. Set Resolution Flow Shift to {H3_VIDEO_FLOW_SHIFT:g}."))
    return issues


class GraphCompiler:
    """Validates a node graph, checks port type compatibility, and builds a CompiledPlan."""

    @classmethod
    def strip_bypassed(cls, graph: GraphPayload) -> GraphPayload:
        """Remove bypassed nodes and pass-through compatible incoming -> outgoing edges automatically (ComfyUI-style)."""
        bypassed_ids = {n.id for n in graph.nodes if n.bypassed}
        if not bypassed_ids:
            return graph

        nodes_by_id = {n.id: n for n in graph.nodes}
        edges = list(graph.edges)

        # Iteratively bypass nodes so chains of consecutive bypassed nodes also pass through cleanly
        for b_id in bypassed_ids:
            b_node = nodes_by_id.get(b_id)
            b_cls = NodeRegistry.get(b_node.type) if b_node else None
            in_edges = [e for e in edges if e.target == b_id]
            out_edges = [e for e in edges if e.source == b_id]
            kept = [e for e in edges if e.source != b_id and e.target != b_id]

            bridged: list[GraphEdge] = []
            for ie in in_edges:
                in_port = next((p for p in b_cls.spec.inputs if p.id == ie.target_handle), None) if b_cls else None
                for oe in out_edges:
                    out_port = next((p for p in b_cls.spec.outputs if p.id == oe.source_handle), None) if b_cls else None
                    compatible = (
                        in_port is not None
                        and out_port is not None
                        and (
                            in_port.port_type == out_port.port_type
                            or in_port.port_type.value == "ANY"
                            or out_port.port_type.value == "ANY"
                        )
                    )
                    if compatible:
                        bridged.append(
                            GraphEdge(
                                id=f"bypass_{ie.id}_{oe.id}",
                                source=ie.source,
                                source_handle=ie.source_handle,
                                target=oe.target,
                                target_handle=oe.target_handle,
                            )
                        )
            edges = kept + bridged

        active_nodes = [n for n in graph.nodes if n.id not in bypassed_ids]
        return GraphPayload(
            name=graph.name,
            tab_id=graph.tab_id,
            target_node_id=graph.target_node_id,
            modality=graph.modality,
            nodes=active_nodes,
            edges=edges,
        )

    @classmethod
    def strip_unconnected(cls, graph: GraphPayload) -> GraphPayload:
        """A training runs only what is wired to its Trainer Engine, as ComfyUI runs only what feeds an output:
        an unconnected node (a stray Dataset Loader) is left out, so lookups by node type never pick it up."""
        if not any(n.type == "trainer_engine" for n in graph.nodes):
            return graph
        keep = training_component(graph)
        trainers = {n.id for n in graph.nodes if n.type == "trainer_engine"}
        if len(keep) == len(graph.nodes) or keep <= trainers:  # a trainer without any cable: nothing to go by
            return graph
        return graph.model_copy(update={
            "nodes": [n for n in graph.nodes if n.id in keep],
            "edges": [e for e in graph.edges if e.source in keep and e.target in keep]})

    @classmethod
    def validate(cls, graph: GraphPayload) -> ValidationResult:
        graph = cls.strip_bypassed(graph)
        issues: list[ValidationIssue] = []
        nodes_by_id: dict[str, GraphNode] = {n.id: n for n in graph.nodes}

        if not graph.nodes:
            issues.append(ValidationIssue(level="error", message="Workflow graph has no nodes."))
            return ValidationResult(valid=False, issues=issues)

        # 0. Every node needs its own id: cables name nodes by id, so a repeated id makes them ambiguous
        seen_ids: set[str] = set()
        for node in graph.nodes:
            if node.id in seen_ids:
                issues.append(ValidationIssue(
                    level="error", node_id=node.id, code="duplicate_node_id", args={"id": node.id},
                    message=f"Two nodes share the id '{node.id}'. Every node needs a unique id: delete one of them "
                            "and add it again (or re-import the workflow, which renames repeated ids)."))
            seen_ids.add(node.id)

        # 1. Validate node types & custom loss formulas
        for node in graph.nodes:
            node_cls = NodeRegistry.get(node.type)
            if node_cls is None:
                issues.append(
                    ValidationIssue(
                        level="error",
                        node_id=node.id,
                        message=f"Unknown node type '{node.type}'.",
                    )
                )
                continue

            if node.type == "custom_loss":
                formula = str(node.params.get("formula", "mse(pred, target)"))
                try:
                    compile_loss_expression(formula)
                except LossExpressionError as exc:
                    issues.append(
                        ValidationIssue(
                            level="error",
                            node_id=node.id,
                            message=f"Invalid custom loss formula: {exc}",
                        )
                    )

        # 2. Validate edges and port types
        adjacency: dict[str, list[str]] = defaultdict(list)
        in_degree: dict[str, int] = {n.id: 0 for n in graph.nodes}
        connected_inputs: dict[tuple[str, str], int] = defaultdict(int)

        for edge in graph.edges:
            src_node = nodes_by_id.get(edge.source)
            tgt_node = nodes_by_id.get(edge.target)
            if not src_node or not tgt_node:
                issues.append(
                    ValidationIssue(
                        level="error",
                        edge_id=edge.id,
                        message="Edge references a missing source or target node.",
                    )
                )
                continue

            src_cls = NodeRegistry.get(src_node.type)
            tgt_cls = NodeRegistry.get(tgt_node.type)
            if not src_cls or not tgt_cls:
                continue

            src_port = next((p for p in src_cls.spec.outputs if p.id == edge.source_handle), None)
            tgt_port = next((p for p in tgt_cls.spec.inputs if p.id == edge.target_handle), None)

            if src_port is None:
                issues.append(
                    ValidationIssue(
                        level="error",
                        edge_id=edge.id,
                        node_id=src_node.id,
                        message=f"Output port '{edge.source_handle}' does not exist on '{src_node.type}'.",
                    )
                )
                continue

            if tgt_port is None:
                issues.append(
                    ValidationIssue(
                        level="error",
                        edge_id=edge.id,
                        node_id=tgt_node.id,
                        message=f"Input port '{edge.target_handle}' does not exist on '{tgt_node.type}'.",
                    )
                )
                continue

            if connected_inputs[(edge.target, edge.target_handle)]:
                issues.append(ValidationIssue(
                    level="error", node_id=tgt_node.id, edge_id=edge.id, code="input_already_connected",
                    args={"port": tgt_port.label},
                    message=f"Input '{tgt_port.label}' already has a cable. Disconnect it or use a Merge node.",
                ))
                continue

            _tensor_compat = (
                (src_port.port_type.value == "TENSOR" and tgt_port.port_type.value in {"TENSOR", "LATENT", "CONDITIONING", "PREDICTION", "MEDIA_BATCH", "GUIDE_BATCH"})
                or (tgt_port.port_type.value == "TENSOR" and src_port.port_type.value in {"TENSOR", "LATENT", "CONDITIONING", "PREDICTION", "MEDIA_BATCH", "GUIDE_BATCH"})
            )
            # pictures made by a branch (grayscale, blur, edges of the targets) can serve as the references of a pair
            _media_as_guide = src_port.port_type.value == "MEDIA_BATCH" and tgt_port.port_type.value == "GUIDE_BATCH"
            if (
                src_port.port_type != tgt_port.port_type
                and src_port.port_type.value != "ANY"
                and tgt_port.port_type.value != "ANY"
                and not _tensor_compat
                and not _media_as_guide
            ):
                issues.append(
                    ValidationIssue(
                        level="error",
                        node_id=tgt_node.id,
                        edge_id=edge.id,
                        message=(
                            f"Port mismatch on '{tgt_cls.spec.title}': '{src_port.label}' ({src_port.port_type.value}) "
                            f"cannot connect to '{tgt_port.label}' ({tgt_port.port_type.value})."
                        ),
                    )
                )
                continue

            adjacency[edge.source].append(edge.target)
            in_degree[edge.target] += 1
            connected_inputs[(edge.target, edge.target_handle)] += 1

            # 2b. Cross-node architecture & tensor shape compatibility checks
            if src_node.type == "vae_encoder" and tgt_node.type == "dit_model":
                v_spec = resolve_vae_spec(str(src_node.params.get("vae_type", "")))
                d_spec = resolve_dit_spec(str(tgt_node.params.get("architecture", "")))
                if v_spec and d_spec and v_spec["latent_channels"] != d_spec["expected_vae_channels"]:
                    issues.append(
                        ValidationIssue(
                            level="error",
                            node_id=tgt_node.id,
                            edge_id=edge.id,
                            message=(
                                f"Latent channel mismatch: VAE outputs {v_spec['latent_channels']}ch "
                                f"({v_spec['output_shape']}), but {tgt_node.params.get('architecture')} expects "
                                f"{d_spec['expected_vae_channels']}ch ({d_spec['input_latent_shape']}). "
                                f"Match the VAE or insert a 'Tensor Adapter / Projection' node between them."
                            ),
                        )
                    )
            elif src_node.type == "vae_encoder" and tgt_node.type == "vae_decoder":
                enc_spec = resolve_vae_spec(str(src_node.params.get("vae_type", "")))
                dec_spec = resolve_vae_spec(str(tgt_node.params.get("vae_type", "")))
                if enc_spec and dec_spec and enc_spec["latent_channels"] != dec_spec["latent_channels"]:
                    issues.append(
                        ValidationIssue(
                            level="error",
                            node_id=tgt_node.id,
                            edge_id=edge.id,
                            message=(
                                f"VAE Encoder/Decoder mismatch: Encoder outputs {enc_spec['latent_channels']}ch "
                                f"({enc_spec['spatial_compression']}), but Decoder expects {dec_spec['latent_channels']}ch "
                                f"({dec_spec['spatial_compression']})."
                            ),
                        )
                    )
            elif src_node.type == "dit_model" and tgt_node.type == "vae_decoder":
                d_spec = resolve_dit_spec(str(src_node.params.get("architecture", "")))
                dec_spec = resolve_vae_spec(str(tgt_node.params.get("vae_type", "")))
                if d_spec and dec_spec and d_spec["expected_vae_channels"] != dec_spec["latent_channels"]:
                    issues.append(
                        ValidationIssue(
                            level="error",
                            node_id=tgt_node.id,
                            edge_id=edge.id,
                            message=(
                                f"Backbone/Decoder mismatch: {src_node.params.get('architecture')} predicts "
                                f"{d_spec['expected_vae_channels']}ch latents, but Decoder expects {dec_spec['latent_channels']}ch."
                            ),
                        )
                    )
            elif src_node.type == "text_encoder" and tgt_node.type == "dit_model":
                t_spec = resolve_text_encoder_spec(str(src_node.params.get("encoder_arch", "")))
                d_spec = resolve_dit_spec(str(tgt_node.params.get("architecture", "")))
                if t_spec and d_spec and t_spec["hidden_dim"] != d_spec["expected_text_dim"]:
                    issues.append(
                        ValidationIssue(
                            level="error",
                            node_id=tgt_node.id,
                            edge_id=edge.id,
                            message=(
                                f"Conditioning dim mismatch: Text Encoder outputs {t_spec['hidden_dim']}d "
                                f"({t_spec['output_shape']}), but {tgt_node.params.get('architecture')} expects "
                                f"{d_spec['expected_text_dim']}d. "
                                f"Match the Text Encoder or insert a 'Tensor Adapter / Projection' node between them."
                            ),
                        )
                    )
            elif src_node.type == "tensor_adapter" and tgt_node.type == "dit_model":
                out_dim = int(src_node.params.get("target_channels_or_dim", 0))
                d_spec = resolve_dit_spec(str(tgt_node.params.get("architecture", "")))
                if d_spec:
                    if edge.target_handle == "latent" and out_dim != d_spec["expected_vae_channels"]:
                        issues.append(
                            ValidationIssue(
                                level="warning",
                                node_id=src_node.id,
                                edge_id=edge.id,
                                message=(
                                    f"Tensor Adapter target mismatch: Adapter outputs {out_dim}ch, "
                                    f"but {tgt_node.params.get('architecture')} expects {d_spec['expected_vae_channels']}ch latents. "
                                    f"Set 'Target Channels / Dim' to {d_spec['expected_vae_channels']}."
                                ),
                            )
                        )
                    elif edge.target_handle == "conditioning" and out_dim != d_spec["expected_text_dim"]:
                        issues.append(
                            ValidationIssue(
                                level="warning",
                                node_id=src_node.id,
                                edge_id=edge.id,
                                message=(
                                    f"Tensor Adapter target mismatch: Adapter outputs {out_dim}d, "
                                    f"but {tgt_node.params.get('architecture')} expects {d_spec['expected_text_dim']}d conditioning. "
                                    f"Set 'Target Channels / Dim' to {d_spec['expected_text_dim']}."
                                ),
                            )
                        )
            elif src_node.type == "tensor_adapter" and tgt_node.type == "vae_decoder":
                out_dim = int(src_node.params.get("target_channels_or_dim", 0))
                dec_spec = resolve_vae_spec(str(tgt_node.params.get("vae_type", "")))
                if dec_spec and out_dim != dec_spec["latent_channels"]:
                    issues.append(
                        ValidationIssue(
                            level="warning",
                            node_id=src_node.id,
                            edge_id=edge.id,
                            message=(
                                f"Tensor Adapter target mismatch: Adapter outputs {out_dim}ch, "
                                f"but VAE Decoder expects {dec_spec['latent_channels']}ch. "
                                f"Set 'Target Channels / Dim' to {dec_spec['latent_channels']}."
                            ),
                        )
                    )

        # 3. Check required inputs. In a training graph, nodes that feed the trainer must be wired as the graph
        # shows it: an unconnected required input there is an error, not a hint.
        upstream = training_upstream(graph)
        for node in graph.nodes:
            node_cls = NodeRegistry.get(node.type)
            if not node_cls:
                continue
            for inp in node_cls.spec.inputs:
                if node.type == "dit_model" and inp.id == "latent" and is_sampler_backbone(node.id, nodes_by_id, graph.edges):
                    continue
                if inp.required and connected_inputs[(node.id, inp.id)] == 0:
                    # data a node feeding the trainer needs (targets, guides, captions) must arrive by cable; other
                    # inputs (a loss's prediction, the trainer's optimizer) have documented fallbacks
                    feeding = (upstream is not None and node.id in upstream
                               and inp.port_type.value in DATA_PORTS)
                    issues.append(
                        ValidationIssue(
                            level="error" if feeding else "warning",
                            node_id=node.id,
                            code="required_input_missing" if feeding else None,
                            args={"input": inp.label, "node": node_cls.spec.title},
                            message=f"Required input '{inp.label}' on '{node_cls.spec.title}' is not connected."
                                    + (" The training would not use what the graph shows: connect it." if feeding else ""),
                        )
                    )
        linked = training_component(graph) if upstream is not None else set()
        if upstream is not None and not linked <= {n.id for n in graph.nodes if n.type == "trainer_engine"}:
            for node in graph.nodes:
                if node.id not in linked:
                    issues.append(ValidationIssue(
                        level="warning", node_id=node.id, code="node_not_connected", args={"node": node.id},
                        message=f"'{node.id}' has no cable to the training, so it does not run (like an unconnected "
                                "node in ComfyUI). Wire it in or delete it."))

        if not any(node.type == "trainer_engine" for node in graph.nodes):
            for edge in graph.edges:
                source, sampler = nodes_by_id.get(edge.source), nodes_by_id.get(edge.target)
                if (source and sampler and sampler.type == "sample_generator"
                        and edge.source_handle == "model" and edge.target_handle == "model"
                        and uses_local_transformer_file(source) and not connected_inputs[(sampler.id, "vae_weights")]):
                    issues.append(ValidationIssue(
                        level="error", node_id=sampler.id, code="inference_vae_required",
                        message="Validation Sampler: connect a Model File with compatible VAE weights when the Backbone uses a local .safetensors.",
                    ))

        for edge in graph.edges:
            source, sampler = nodes_by_id.get(edge.source), nodes_by_id.get(edge.target)
            if (source and source.type == "model_file" and sampler and sampler.type == "sample_generator"
                    and edge.target_handle == "vae_weights"):
                path = str(source.params.get("path") or "").strip()
                if path and not path.lower().endswith(".safetensors"):
                    issues.append(ValidationIssue(
                        level="error", node_id=source.id, code="inference_vae_file_type",
                        message="Select a VAE .safetensors file in the Model File connected to VAE Weights.",
                    ))

        # 3b. Pairs and references that go nowhere: the training would quietly not use them
        feeds = {e.source for e in graph.edges}
        for node in graph.nodes:
            if node.type == "dataset_pair" and node.id not in feeds:
                issues.append(ValidationIssue(
                    level="warning", node_id=node.id, code="pairs_unused",
                    message="The Pair Builder's output is not connected, so the training does not use its pairs. "
                            "Wire its Target output to the node the targets went to (Augment or the VAE Encoder)."))
        # masks and the Masked Loss node only work together
        masking = [n for n in graph.nodes if n.type == "masked_loss" and n.id in feeds]
        loaders = [n for n in graph.nodes if n.type == "dataset_loader"]
        with_masks = [n for n in loaders if str(n.params.get("mask_source", "none") or "none") != "none"]
        if masking and loaders and not with_masks:
            issues.append(ValidationIssue(
                level="warning", node_id=masking[0].id, code="masked_loss_without_masks",
                message="Masked Loss has no masks to read: set 'Loss Mask' on the Dataset Loader to a mask folder or "
                        "the alpha channel."))
        if with_masks and not masking:
            issues.append(ValidationIssue(
                level="warning", node_id=with_masks[0].id, code="masks_unused",
                message="The Dataset Loader reads loss masks, but no Masked Loss node uses them. Put a Masked Loss "
                        "between the Custom Loss and the Trainer Engine, or set 'Loss Mask' to none."))
        issues.extend(_h3_video_flow_shift_issues(graph, feeds))

        # 4. Topological sort (detect cycles)
        queue = deque([nid for nid, deg in in_degree.items() if deg == 0])
        order: list[str] = []
        while queue:
            curr = queue.popleft()
            order.append(curr)
            for nxt in adjacency[curr]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if len(order) != len(graph.nodes):
            cycle_node = next((nid for nid in in_degree if nid not in set(order)), None)
            issues.append(
                ValidationIssue(
                    level="error",
                    node_id=cycle_node,
                    message="Cycle detected in training workflow graph. Remove circular links so data flows forward (DAG).",
                )
            )

        has_errors = any(i.level == "error" for i in issues)
        return ValidationResult(valid=not has_errors, execution_order=order, issues=issues)

    @classmethod
    def slice_upstream(cls, graph: GraphPayload, target_node_id: str) -> GraphPayload:
        """Extracts only the target node and all upstream ancestor nodes feeding into it."""
        nodes_by_id = {n.id: n for n in graph.nodes}
        if target_node_id not in nodes_by_id:
            raise ValueError(f"Target node '{target_node_id}' not found in graph.")

        reverse_adj: dict[str, list[str]] = defaultdict(list)
        for e in graph.edges:
            reverse_adj[e.target].append(e.source)

        visited: set[str] = {target_node_id}
        queue = deque([target_node_id])
        while queue:
            curr = queue.popleft()
            for parent in reverse_adj[curr]:
                if parent in nodes_by_id and parent not in visited:
                    visited.add(parent)
                    queue.append(parent)

        sub_nodes = [n for n in graph.nodes if n.id in visited]
        sub_edges = [e for e in graph.edges if e.source in visited and e.target in visited]
        target_cls = NodeRegistry.get(nodes_by_id[target_node_id].type)
        target_label = target_cls.spec.title if target_cls else target_node_id
        return GraphPayload(
            name=re.sub(r'( \[Up To: [^\]]*\]( \([0-9a-f]+\))?)+', '', graph.name) + f" [Up To: {target_label}]",
            tab_id=graph.tab_id,
            target_node_id=None,
            modality=graph.modality,
            nodes=sub_nodes,
            edges=sub_edges,
        )

    @classmethod
    def compile(cls, graph: GraphPayload) -> CompiledPlan:
        if graph.target_node_id:
            graph = cls.slice_upstream(graph, graph.target_node_id)
        graph = cls.strip_bypassed(graph)
        validation = cls.validate(graph)
        graph = cls.strip_unconnected(graph)
        if not validation.valid:
            errors = "; ".join(i.message for i in validation.issues if i.level == "error")
            raise ValueError(f"Graph validation failed: {errors}")

        nodes_by_id = {n.id: n for n in graph.nodes}

        # Extract high-level summary for trainer & UI
        summary: dict = {"node_count": len(graph.nodes), "edge_count": len(graph.edges)}
        for node in graph.nodes:
            if node.type == "dataset_loader":
                summary["dataset_source"] = node.params.get("source_type", "local_folder")
                summary["modality"] = node.params.get("modality", graph.modality)
            elif node.type == "dit_model":
                summary["model_arch"] = node.params.get("architecture", "")
            elif node.type == "optimizer":
                summary["optimizer"] = node.params.get("optimizer_type", "AdamW8bit")
                summary["learning_rate"] = node.params.get("learning_rate", 1e-4)
            elif node.type == "custom_loss":
                summary["loss_formula"] = node.params.get("formula", "mse(pred, target)")
            elif node.type == "trainer_engine":
                summary["steps"] = int(node.params.get("max_steps", 120))
                summary["distributed_strategy"] = node.params.get("distributed_strategy", "auto_ddp")
                summary["num_gpus"] = int(node.params.get("num_gpus", 1))
                summary["precision"] = node.params.get("precision", "bf16")

        return CompiledPlan(
            workflow_name=graph.name,
            modality=graph.modality,
            execution_order=validation.execution_order,
            nodes_by_id=nodes_by_id,
            edges=graph.edges,
            summary=summary,
        )
