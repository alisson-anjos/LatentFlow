"""Unit tests for EntroPack LoRA/Distill training support in LatentFlow."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.entropack import (
    EntroPackLinear,
    EntroPackSlabReader,
    is_entropack_path,
)
from latentflow.models.common.lora import inject_lora
from latentflow.models.magi2.transformer import Magi2Config, Magi2Transformer


def test_templates_valid():
    tpl_dir = ROOT / "templates"
    for name in (
        "56_magi2_entropack_video_lora.json",
        "57_magi2_entropack_character_lora.json",
        "58_magi2_entropack_video_distill.json",
    ):
        p = tpl_dir / name
        assert p.is_file(), f"Missing template {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert "nodes" in data and "edges" in data
        dit = [n for n in data["nodes"] if n["type"] == "dit_model"]
        assert len(dit) == 1
        assert dit[0]["params"]["quantization"] == "entropack"
        assert dit[0]["params"]["gradient_checkpointing"] is True
        lora_nodes = [n for n in data["nodes"] if n["type"] == "lora_adapter"]
        assert len(lora_nodes) == 1
        tm = lora_nodes[0]["params"]["target_modules"]
        assert "linear_qkv" in tm and "shared_gate_up_proj" in tm and "W_gate_up" not in tm


def test_is_entropack_path_and_reader():
    import entropack as ep

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Build synthetic single-file unified checkpoint
        w = torch.randn(32, 64, device=dev, dtype=torch.bfloat16)
        cfg = ep.EntroPackLossyConfig(target_bpp=3.4)
        blob = ep.compress(w, cfg).state_dict()["entropack_quant_state"].cpu()
        uni = root / "entropack_tiny_unified.safetensors"
        save_file(
            {"block.layers.0.attn.linear_proj.weight.ep_slab_000": blob},
            str(uni),
            metadata={"entropack_format": "magi2_entropack_v1", "target_bpp": "3.4", "non_moe_bpp": "6.0", "chunk_experts": "1"},
        )
        assert is_entropack_path(uni)
        assert not is_entropack_path(root)

        r = EntroPackSlabReader(uni, dev, ram_cache_gb=0.1)
        try:
            y = r.load_slab_tensor("block.layers.0.attn.linear_proj.weight.ep_slab_000", dev, is_non_moe=True)
            assert y.shape == w.shape and torch.isfinite(y).all()
        finally:
            r.close()


def test_entropack_linear_and_moe_lora_backward():
    if not torch.cuda.is_available():
        print("SKIP CUDA test (no GPU)")
        return
    import entropack as ep

    dev = torch.device("cuda")
    ep_cfg = ep.EntroPackLossyConfig(target_bpp=3.4)

    def _pack(t: torch.Tensor) -> torch.Tensor:
        return ep.compress(t.to(dev, torch.bfloat16).contiguous(), ep_cfg).state_dict()["entropack_quant_state"].cpu()

    with tempfile.TemporaryDirectory() as td:
        sdir = Path(td) / "ep_sharded"
        sdir.mkdir()
        tensors: dict[str, torch.Tensor] = {}

        # Tiny 1-layer MoE MAGI-2 config
        cfg = Magi2Config(
            hidden_size=64,
            num_layers=1,
            num_heads_q=4,
            num_heads_kv=2,
            head_dim=16,
            dense_intermediate_size=64,
            dense_first_layers=0,
            dense_last_layers=0,
            num_moe_heads=2,
            num_experts=2,
            top_k=1,
            expert_intermediate_size=32,
            shared_intermediate_size=32,
            modality_intermediate_size=32,
            video_channels=4,
            video_patch_size=(1, 1, 1),
            audio_channels=4,
            text_dim=32,
        )
        # Synthesize matching keys in MAGI-2-ComfyUI naming
        d_head = 64 // 2
        tensors["block.layers.0.attention.linear_qkv.weight.ep_slab_000"] = _pack(torch.randn(3 * (64 + 2 * 32), 64))
        tensors["block.layers.0.attention.linear_proj.weight.ep_slab_000"] = _pack(torch.randn(3 * 64, 64))
        tensors["block.layers.0.attention.linear_g.weight"] = torch.randn(4, 64, dtype=torch.bfloat16)
        tensors["block.layers.0.attention.sinks"] = torch.zeros(4)
        tensors["block.layers.0.attention.pre_norm.weight"] = torch.ones(3, 64)
        tensors["block.layers.0.attention.q_norm.weight"] = torch.ones(3, 16)
        tensors["block.layers.0.attention.k_norm.weight"] = torch.ones(3, 16)
        tensors["block.layers.0.post_attn_norm.weight"] = torch.ones(3, 64)
        tensors["block.layers.0.post_mlp_norm.weight"] = torch.ones(3, 64)
        tensors["block.layers.0.mlp.pre_norm.weight"] = torch.ones(3, 64)
        tensors["block.layers.0.mlp.split_linear.weight.ep_slab_000"] = _pack(torch.randn(64, 64))
        tensors["block.layers.0.mlp.merge_linear.weight.ep_slab_000"] = _pack(torch.randn(64, 64))
        tensors["block.layers.0.mlp.shared_gate_up_proj.weight.ep_slab_000"] = _pack(torch.randn(64, 64))
        tensors["block.layers.0.mlp.shared_down_proj.weight.ep_slab_000"] = _pack(torch.randn(64, 32))
        tensors["block.layers.0.mlp.modality_gate_up_proj.weight.ep_slab_000"] = _pack(torch.randn(3 * 64, 64))
        tensors["block.layers.0.mlp.modality_down_proj.weight.ep_slab_000"] = _pack(torch.randn(3 * 64, 32))
        tensors["block.layers.0.mlp.moe_mlp.router.weight"] = torch.randn(4, d_head)
        tensors["block.layers.0.mlp.moe_mlp.router.expert_bias"] = torch.zeros(4)
        # chunk_experts = 2 (2 slabs total for 4 total experts across 2 heads)
        for s in range(2):
            tensors[f"block.layers.0.mlp.moe_mlp.W_gate_up.ep_slab_{s:03d}"] = _pack(torch.randn(2 * 64, d_head))
            tensors[f"block.layers.0.mlp.moe_mlp.W_down.ep_slab_{s:03d}"] = _pack(torch.randn(2 * d_head, 32))

        save_file(tensors, str(sdir / "model-00001-of-00001.safetensors"))
        (sdir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"format": "magi2_entropack_v1", "target_bpp": 3.4, "non_moe_bpp": 6.0, "chunk_experts": 2},
                    "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors},
                }
            ),
            encoding="utf-8",
        )
        assert is_entropack_path(sdir)

        model = Magi2Transformer(cfg).to(device=dev, dtype=torch.bfloat16)
        reader = EntroPackSlabReader(sdir, dev, ram_cache_gb=0.5)
        model.attach_entropack_streamer(reader, dev)
        model.gradient_checkpointing = True
        assert any(isinstance(m, EntroPackLinear) for m in model.modules())

        # Use the exact explicit target_modules string from template 56 via Magi2Backend regex logic
        tpl56 = json.loads((ROOT / "templates" / "56_magi2_entropack_video_lora.json").read_text(encoding="utf-8"))
        tm_str = next(n for n in tpl56["nodes"] if n["type"] == "lora_adapter")["params"]["target_modules"]
        targets = [(t.strip() if "\\" in t else t.strip().replace(".", r"\.")) for t in tm_str.split(",") if t.strip()]
        params = inject_lora(model, targets, rank=4, alpha=4.0, adapter=AdapterSpec(), device=dev)
        assert len(params) > 0

        vid = torch.randn(1, 4, 2, 4, 4, device=dev, dtype=torch.bfloat16)
        aud = torch.randn(1, 6, 4, device=dev, dtype=torch.bfloat16)
        txt = torch.randn(1, 3, 32, device=dev, dtype=torch.bfloat16)
        vs = torch.tensor([0.5], device=dev)
        as_ = torch.tensor([0.5], device=dev)

        vp, ap = model(vid, aud, txt, vs, as_)
        loss = (vp.float() ** 2).mean() + (ap.float() ** 2).mean()
        loss.backward()

        grads = [p.grad for p in params if p.grad is not None]
        assert len(grads) > 0, "Expected nonzero LoRA grads through EntroPack streamer!"
        assert all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum().item() > 0 for g in grads)
        model.close_streamer()


if __name__ == "__main__":
    test_templates_valid()
    print("PASS test_templates_valid")
    test_is_entropack_path_and_reader()
    print("PASS test_is_entropack_path_and_reader")
    test_entropack_linear_and_moe_lora_backward()
    print("PASS test_entropack_linear_and_moe_lora_backward")
