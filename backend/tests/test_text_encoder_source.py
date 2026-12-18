"""The local file picked on the Text Encoder node is what training loads (no download of the default)."""

from __future__ import annotations

from pathlib import Path

import latentflow.nodes  # noqa: F401  (registers the node types)
from latentflow.core import GraphCompiler, GraphEdge, GraphNode, GraphPayload
from latentflow.models.common import text_encoder_source as source
from latentflow.models.minimax_h3.video_weights import H3VideoFiles


def _plan(te_path: str, bypassed: bool = False):
    return GraphCompiler.compile(GraphPayload(name="t", nodes=[
        GraphNode(id="te", type="text_encoder", params={"model_repo_or_path": te_path}, bypassed=bypassed),
        GraphNode(id="cache", type="latent_cache"),
        GraphNode(id="dit", type="dit_model", params={"architecture": "MiniMax-H3-Video-Ref2VA"}),
    ], edges=[
        GraphEdge(id="a", source="te", source_handle="conditioning", target="cache", target_handle="conditioning"),
        GraphEdge(id="b", source="cache", source_handle="conditioning", target="dit", target_handle="conditioning"),
    ]))


def test_the_node_file_reaches_the_backend_through_a_cache(tmp_path: Path) -> None:
    weights = tmp_path / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    weights.write_bytes(b"x")
    params = source.training_text_encoder_params(_plan(str(weights)), {"a": 1}, tmp_path / "workspace")
    assert params == {"a": 1, source.PARAM: str(weights)}
    files = H3VideoFiles(params, "ref2va")
    assert source.text_encoder_file(files.params, lambda: (_ for _ in ()).throw(AssertionError("downloaded"))) == weights


def test_hub_ids_missing_files_and_bypassed_nodes_keep_the_download(tmp_path: Path) -> None:
    weights = tmp_path / "te.safetensors"
    weights.write_bytes(b"x")
    for raw, bypassed in (("Qwen/Qwen3-4B", False), (str(tmp_path / "gone.safetensors"), False), ("", False),
                          (str(weights), True)):
        params = source.training_text_encoder_params(_plan(raw, bypassed), {}, tmp_path)
        assert source.PARAM not in params, raw
        assert source.text_encoder_file(params, lambda: Path("downloaded")) == Path("downloaded")
