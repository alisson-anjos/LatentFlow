from __future__ import annotations

from latentflow.core.compiler import GraphCompiler
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload


def test_bypass_node_passes_through_compatible_wires() -> None:
    graph = GraphPayload(
        name="Bypass Test",
        modality="image",
        nodes=[
            GraphNode(id="ds", type="dataset_loader", params={"modality": "image"}),
            GraphNode(id="vae", type="vae_encoder", params={"vae_type": "MiniMax-H3 Image VAE (24ch 16x CNN/ViT)"}),
            GraphNode(id="cache", type="latent_cache", params={}, bypassed=True),
            GraphNode(id="dit", type="dit_model", params={"architecture": "MiniMax-H3-Image"}),
            GraphNode(id="accel", type="kernel_accelerator", params={}, bypassed=True),
        ],
        edges=[
            GraphEdge(id="e1", source="ds", source_handle="media", target="vae", target_handle="media"),
            GraphEdge(id="e2", source="vae", source_handle="latent", target="cache", target_handle="latent"),
            GraphEdge(id="e3", source="cache", source_handle="latent", target="dit", target_handle="latent"),
            GraphEdge(id="e4", source="accel", source_handle="device", target="dit", target_handle="device"),
        ],
    )

    plan = GraphCompiler.compile(graph)
    assert "cache" not in plan.nodes_by_id
    assert "accel" not in plan.nodes_by_id
    assert "vae" in plan.nodes_by_id
    assert "dit" in plan.nodes_by_id
    assert any(e.source == "vae" and e.target == "dit" and e.target_handle == "latent" for e in plan.edges)
