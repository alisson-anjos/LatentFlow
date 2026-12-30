"""Unit tests for EntroPack LoRA/Distill training support in LatentFlow."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.entropack import (
    EntroPackSlabReader,
    is_entropack_path,
)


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
    ep = pytest.importorskip("entropack")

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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="EntroPack decodes on an NVIDIA GPU")
def test_lora_learns_on_entropack_weights(tmp_path):
    """Packed and ordinary weights give nearly the same picture and LoRA gradients."""
    ep = pytest.importorskip("entropack")
    from latentflow.models.magi2 import Magi2Config, Magi2Transformer
    from latentflow.training.backends.magi2 import Magi2Backend

    cuda = torch.device("cuda")
    cfg = Magi2Config(hidden_size=256, num_layers=3, num_streams=2, num_heads_q=4, num_heads_kv=2, head_dim=64,
                      dense_first_layers=1, dense_last_layers=1, dense_intermediate_size=256, num_moe_heads=1, num_experts=4,
                      top_k=2, routed_size=256, expert_intermediate_size=256, shared_intermediate_size=256,
                      modality_intermediate_size=256, video_channels=4, audio_channels=4, text_dim=12, time_channels=8)
    torch.manual_seed(3)
    plain = {name: (torch.ones(shape) if "norm" in name else torch.zeros(shape) if name.endswith(("sinks", "bias"))
                    else torch.randn(shape) / shape[-1] ** 0.5)
             for name, shape in Magi2Transformer(cfg).weight_names().items()}

    def pack(tensor, bpp):
        packed = ep.compress(tensor.to(cuda, torch.bfloat16).contiguous(), ep.EntroPackLossyConfig(target_bpp=bpp))
        return packed.state_dict()["entropack_quant_state"].cpu()

    stored = {}
    for name, tensor in plain.items():
        if name.endswith((".W_gate_up", ".W_down")):
            for slab, part in enumerate(tensor.split(2)):  # two experts in each part
                stored[f"{name}.ep_slab_{slab:03d}"] = pack(part.reshape(-1, part.shape[-1]), 5.0)
        elif "linear_qkv" in name or "gate_up_proj" in name:
            stored[f"{name}.ep_slab_000"] = pack(tensor, 6.0)
        else:
            stored[name] = tensor
    save_file({k: v.contiguous() for k, v in plain.items()}, str(tmp_path / "plain.safetensors"))
    save_file({k: v.contiguous() for k, v in stored.items()}, str(tmp_path / "packed.safetensors"),
              metadata={"entropack_format": "magi2_entropack_v1", "target_bpp": "5.0", "non_moe_bpp": "6.0", "chunk_experts": "2"})

    def run(file):
        backend = Magi2Backend({"model_path": str(tmp_path / file), "magi2_config": cfg}, cuda)
        backend.load_transformer(True)
        params = backend.add_lora(4, 4.0, "attention.linear_qkv, mlp.shared_gate_up_proj", AdapterSpec("LoRA"))
        torch.manual_seed(5)
        for p in params:
            torch.nn.init.normal_(p, std=0.05)
        torch.manual_seed(4)
        video, sound = backend.transformer(torch.randn(4, 2, 3, 4).to(cuda), torch.randn(5, 4).to(cuda),
                                           torch.randn(4, 12).to(cuda), 0.7, 0.45, 12.5)
        (video.square().mean() + sound.square().mean()).backward()
        return video.detach().float(), torch.cat([p.grad.flatten().float() for p in params])

    (a, grad_a), (b, grad_b) = run("plain.safetensors"), run("packed.safetensors")
    assert 0 < float((a - b).norm() / a.norm()) < 0.2
    assert float(torch.nn.functional.cosine_similarity(grad_a, grad_b, dim=0)) > 0.95


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
