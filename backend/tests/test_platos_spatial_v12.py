from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image

import latentflow.nodes  # noqa: F401
from latentflow import mcp_routes, mcp_server
from latentflow.core.registry import NodeRegistry
from latentflow.execution import implemented_node_types
from latentflow.training.platos_spatial_v12 import (
    UnifiedMolmo3BridgeV12,
    load_openworld_grounding_dataset,
    polygon_to_mask,
)


def test_unified_bridge_v12_forward_backward_and_zero_init() -> None:
    bridge = UnifiedMolmo3BridgeV12(d_molmo=64, d_sam=32, d_attn=32, n_heads=4, sam_refiner_res=28)
    h_tgt = torch.randn(196, 64, requires_grad=True)
    h_prompt = torch.randn(8, 64, requires_grad=True)
    sam_feat = torch.randn(1, 32, 72, 72)

    out = bridge.forward_text_only(h_tgt, h_prompt, sam_img_feat=sam_feat)
    assert out["heat_14"].shape == (14, 14)
    assert out["heat_hi"].shape == (28, 28)
    assert out["box_token"].shape == (32,)
    assert out["cls_token"].shape == (32,)
    assert out["geo_stats"].shape == (4,)

    # Zero-initialized refiner starts equal to bilinear upsample of heat_14
    expected_up = torch.nn.functional.interpolate(
        out["heat_14"].unsqueeze(0).unsqueeze(0), size=(28, 28), mode="bilinear", align_corners=False
    )[0, 0]
    assert torch.allclose(out["heat_hi"], expected_up, atol=1e-5)

    # Freeze ref branch and verify only text + 28x28 refiner params train
    bridge.freeze_ref_branch()
    assert not bridge.ref_q_proj.weight.requires_grad
    assert not bridge.box_token_head[0].weight.requires_grad
    assert bridge.txt_q_proj.weight.requires_grad
    assert bridge.txt_sam_refine_28[-1].weight.requires_grad

    loss = out["heat_hi"].mean() + out["box_token"].pow(2).mean() + out["cls_token"].pow(2).mean()
    loss.backward()
    assert bridge.txt_sam_refine_28[-1].weight.grad is not None
    assert bridge.ref_q_proj.weight.grad is None


def test_openworld_dataset_local_json_and_polygon_mask(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (64, 64), (120, 180, 200)).save(img_path)
    manifest = tmp_path / "v12_openworld_dataset.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "source": "RefCOCOplus_val",
                    "image": str(img_path),
                    "expressions": ["woman in polka dot dress"],
                    "ml_expressions": {"pt": "mulher de vestido com bolinhas", "zh": "穿波点裙的女人"},
                    "bbox_cxcywh": [0.5, 0.5, 0.4, 0.6],
                    "poly_norm": [0.3, 0.2, 0.7, 0.2, 0.7, 0.8, 0.3, 0.8],
                }
            ]
        ),
        encoding="utf-8",
    )

    recs = load_openworld_grounding_dataset(manifest, languages=["en", "pt"])
    assert len(recs) == 1
    assert recs[0]["ml_expressions"] == {"pt": "mulher de vestido com bolinhas"}

    mask_28 = polygon_to_mask(recs[0]["poly_norm"], recs[0]["bbox_cxcywh"], 28)
    assert mask_28.shape == (28, 28)
    assert 0.15 < float(mask_28.mean().item()) < 0.35


def test_openworld_node_and_platos_key_v12_specs_and_template() -> None:
    specs = {s.type: s for s in NodeRegistry.list_specs()}
    assert "openworld_grounding_dataset" in specs
    assert "openworld_grounding_dataset" in implemented_node_types()

    pk = specs["platos_key"]
    pk_params = {p.name: p for p in pk.params}
    for req in (
        "spatial_architecture",
        "spatial_base_key_path",
        "spatial_freeze_ref_branch",
        "spatial_causal_dual_readout",
        "spatial_sam_refiner_res",
        "spatial_steps",
        "spatial_grad_accum",
        "spatial_lr",
        "spatial_validate_every",
        "spatial_neg_prob",
        "spatial_multilingual_prob",
    ):
        assert req in pk_params, f"Missing PlatosKeyNode param: {req}"
        assert pk_params[req].visible_when == {"export_variant": ["spatial_grounding_sam3"]}

    tpl_path = Path(__file__).resolve().parents[2] / "templates" / "40_supersam_v12_openworld_spatial_grounding.json"
    tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
    assert tpl["id"] == "supersam_v12_openworld_spatial_grounding"
    node_types = {n["type"] for n in tpl["nodes"]}
    assert {"text_encoder", "openworld_grounding_dataset", "platos_key"} <= node_types


def test_mcp_train_supersam_v12_tool() -> None:
    resp = mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, None)
    tool_names = {t["name"] for t in resp["result"]["tools"]}
    assert "latentflow_train_supersam_v12" in tool_names

    calls: list[tuple[str, str, dict]] = []

    class _FakeClient:
        def request_json(self, method: str, path: str, payload=None, timeout: int = 30):
            calls.append((method, path, payload))
            return {"ok": True}

    handled, res = mcp_routes.dispatch(
        _FakeClient(),
        "latentflow_train_supersam_v12",
        {
            "sam3_checkpoint": "./workspace/models/sam3.1_multiplex_fp16.safetensors",
            "steps": 400,
            "start": False,
        },
    )
    assert handled is True
    assert res["started"] is None
    assert len(calls) == 1
    method, path, payload = calls[0]
    assert method == "POST" and path == "/api/workspaces/push"
    assert len(payload["nodes"]) == 4
    assert len(payload["edges"]) == 3
    pk_node = next(n for n in payload["nodes"] if n["type"] == "platos_key")
    assert pk_node["params"]["spatial_architecture"] == "v12_openworld_28x28"
    assert pk_node["params"]["spatial_steps"] == 400
