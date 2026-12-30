"""MAGI-2: the same numbers as the ComfyUI node, from every weight format, and LoRA files that the node reads."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from latentflow.engine.model_tools.grids import ComfyGroupedA8
from latentflow.models.common.adapters import AdapterSpec, LoRALinear
from latentflow.models.magi2 import Magi2Config, Magi2Transformer, lora_file
from latentflow.models.magi2.sequence import latent_lengths
from latentflow.models.magi2.weights import open_weights
from latentflow.training.backends.magi2 import Magi2Backend

CPU = torch.device("cpu")
GOLDEN = Path(__file__).parent / "fixtures" / "magi2_golden.safetensors"
#: ConvRot turns groups of 256 values: the smallest widths it can pack
SMALL = dict(hidden_size=256, num_layers=3, num_streams=2, num_heads_q=4, num_heads_kv=2, head_dim=64, dense_first_layers=1,
             dense_last_layers=1, dense_intermediate_size=256, num_moe_heads=1, num_experts=4, top_k=2, routed_size=256,
             expert_intermediate_size=256, shared_intermediate_size=256, modality_intermediate_size=256, video_channels=4,
             audio_channels=4, text_dim=12, time_channels=8)


def random_weights(cfg: Magi2Config) -> dict[str, torch.Tensor]:
    torch.manual_seed(3)
    out = {}
    for name, shape in Magi2Transformer(cfg).weight_names().items():
        out[name] = (torch.ones(shape) if "norm" in name else torch.zeros(shape) if name.endswith(("sinks", "bias"))
                     else torch.randn(shape) / shape[-1] ** 0.5)
    return out


def loaded(cfg: Magi2Config, path: Path) -> Magi2Transformer:
    with torch.device("meta"):
        model = Magi2Transformer(cfg)
    model.attach(open_weights(path, cfg, CPU), CPU)
    return model


def sample(cfg: Magi2Config) -> tuple:
    torch.manual_seed(4)
    return (torch.randn(cfg.video_channels, 2, 3, 4), torch.randn(5, cfg.audio_channels), torch.randn(4, cfg.text_dim), 0.7, 0.45, 12.5)


def test_same_output_as_the_node() -> None:
    """The fixture has weights, inputs and the outputs of MAGI-2-ComfyUI's own transformer (scripts in its repository)."""
    data = load_file(str(GOLDEN))
    cfg = Magi2Config(**json.loads(bytes(data.pop("config").tolist())))
    video, audio, text, seen, heard = (data.pop(k).float() for k in ("in.video", "in.audio", "in.text", "out.video", "out.audio"))
    with torch.device("meta"):
        model = Magi2Transformer(cfg)

    class InMemory:
        names = staticmethod(lambda: list(data))
        tensor = staticmethod(lambda name, device: data[name])
        close = staticmethod(lambda: None)

        @staticmethod
        def experts(index, device):
            prefix = f"block.layers.{index}.mlp.moe_mlp"

            class Bank:
                group, rotate = 16, None
                expect = staticmethod(lambda groups: None)
                load = staticmethod(lambda g: tuple(data[f"{prefix}.{part}"][g * 16:(g + 1) * 16].bfloat16() for part in ("W_gate_up", "W_down")))
            return Bank

    model.attach(InMemory, CPU)
    with torch.no_grad():
        got = model(video, audio, text, 0.7, 0.45, 12.5)
    for mine, theirs in zip(got, (seen, heard)):
        assert float((mine - theirs).norm() / theirs.norm()) < 2e-3


def test_packed_weights_give_the_same_picture(tmp_path) -> None:
    pytest.importorskip("comfy_kitchen")
    cfg, packed, fmt = Magi2Config(**SMALL), {}, ComfyGroupedA8(4)
    plain = random_weights(cfg)
    save_file(plain, str(tmp_path / "plain.safetensors"))
    for name, tensor in plain.items():
        big = name.endswith((".W_gate_up", ".W_down")) or ("linear_qkv" in name or "gate_up_proj" in name or "split_linear" in name)
        if not big:
            packed[name] = tensor
            continue
        stem = name.removesuffix(".weight")
        stored, _ = fmt.quantize_chunked(tensor, CPU)
        packed.update({f"{stem}.{suffix}": t for suffix, t in stored.tensors.items()})
        packed[f"{stem}.comfy_quant"] = torch.tensor(list(json.dumps(stored.description).encode()), dtype=torch.uint8)
    save_file({k: v.contiguous() for k, v in packed.items()}, str(tmp_path / "w4a8.safetensors"))
    with torch.no_grad():
        a, b = (loaded(cfg, tmp_path / f"{kind}.safetensors")(*sample(cfg))[0] for kind in ("plain", "w4a8"))
    error = float((a - b).norm() / a.norm())
    assert 0 < error < 0.25  # 4 bits are not exact; a wrong rotation gives an error above 1


def test_gradients_are_the_true_ones(tmp_path, monkeypatch) -> None:
    """Running every layer twice must give the gradient of one ordinary forward pass."""
    cfg = Magi2Config(**{**SMALL, "hidden_size": 32, "num_heads_q": 4, "head_dim": 16, "routed_size": 32})
    save_file(random_weights(cfg), str(tmp_path / "plain.safetensors"))
    backend = Magi2Backend({"model_path": str(tmp_path / "plain.safetensors"), "magi2_config": cfg}, CPU)
    backend.load_transformer(True)
    params = backend.add_lora(4, 4.0, "attention.linear_qkv, mlp.shared_gate_up_proj, mlp.split_linear", AdapterSpec("LoRA"))
    model = backend.transformer
    assert model.routed_gradient  # an adapter in front of the experts needs their gradient
    for p in params:
        torch.nn.init.normal_(p, std=0.05)

    def gradients() -> list[torch.Tensor]:
        for p in params:
            p.grad = None
        video, sound = model(*sample(cfg))
        (video.square().mean() + sound.square().mean()).backward()
        return [p.grad.clone() for p in params]

    streamed = gradients()
    with contextlib.ExitStack() as stack:  # every layer loaded at once, one ordinary graph
        for index in range(cfg.num_layers):
            stack.enter_context(model.loaded(index, experts=True))
        ordinary = SimpleNamespace(apply=lambda x, m, index, layout: m.block.layers[index](x, layout)[0])
        monkeypatch.setattr("latentflow.models.magi2.transformer._Streamed", ordinary)
        monkeypatch.setattr(model, "loaded", lambda index, experts: contextlib.nullcontext())
        plain = gradients()
    for mine, true in zip(streamed, plain):
        assert true.any() and float((mine - true).norm() / true.norm()) < 1e-3


def test_lora_files_and_ranks(tmp_path) -> None:
    cfg = Magi2Config(**SMALL)
    save_file(random_weights(cfg), str(tmp_path / "plain.safetensors"))

    def made(rank: int, alpha: float, targets: str = "attention.linear_qkv, mlp.shared_gate_up_proj") -> Magi2Backend:
        backend = Magi2Backend({"model_path": str(tmp_path / "plain.safetensors"), "magi2_config": SMALL}, CPU)
        backend.load_transformer(True)
        for p in backend.add_lora(rank, alpha, targets, AdapterSpec("LoRA")):
            torch.nn.init.normal_(p, std=0.05)
        return backend

    first = made(4, 2.0)
    first.save_lora(tmp_path / "a.safetensors")
    state = load_file(str(tmp_path / "a.safetensors"))
    assert state["block.layers.0.attention.linear_qkv.lora_A"].shape == (3, 4, 256)
    assert state["block.layers.1.mlp.shared_gate_up_proj.lora_B"].shape == (512, 4)
    bigger = made(8, 8.0)  # another rank and strength in the workflow: the same LoRA
    assert bigger.load_lora(tmp_path / "a.safetensors") == (len(state) // 2, 0)
    changes = [[m.delta_weight() for m in backend.transformer.modules() if isinstance(m, LoRALinear)] for backend in (first, bigger)]
    assert len(changes[0]) > 6
    for a, b in zip(*changes):
        assert float((a - b).norm() / a.norm()) < 0.01
    with pytest.raises(RuntimeError, match="has rank 4"):
        made(2, 2.0).load_lora(tmp_path / "a.safetensors")
    with pytest.raises(RuntimeError, match="no adapter for"):
        made(4, 4.0, "mlp.shared_gate_up_proj").load_lora(tmp_path / "a.safetensors")


def test_wrong_settings_are_explained(tmp_path) -> None:
    cfg = Magi2Config(**SMALL)
    weights = random_weights(cfg)
    save_file(weights, str(tmp_path / "plain.safetensors"))
    backend = Magi2Backend({"model_path": str(tmp_path / "plain.safetensors"), "magi2_config": SMALL}, CPU)
    backend.load_transformer(True)
    with pytest.raises(RuntimeError, match="plain LoRA only"):
        backend.add_lora(4, 4.0, "", AdapterSpec("LoKr"))
    with pytest.raises(RuntimeError, match="no layer called"):
        backend.add_lora(4, 4.0, "nothing_like_this", AdapterSpec("LoRA"))
    with pytest.raises(RuntimeError, match="learns from prompts alone"):
        backend.load_vae()
    weights.pop("post_adapter.final_linear_video.weight")
    save_file(weights, str(tmp_path / "broken.safetensors"))
    with pytest.raises(RuntimeError, match="not a complete MAGI-2 checkpoint: 1 weights missing"):
        loaded(cfg, tmp_path / "broken.safetensors")
    with pytest.raises(FileNotFoundError, match="local_safetensors_or_folder"):
        Magi2Backend({"local_model_path": "/nowhere", "model_source": "local_safetensors_or_folder"}, CPU).files.transformer_path()


def test_names_of_saved_workflows_still_work(tmp_path) -> None:
    save_file(random_weights(Magi2Config(**SMALL)), str(tmp_path / "plain.safetensors"))
    backend = Magi2Backend({"model_path": str(tmp_path / "plain.safetensors"), "magi2_config": SMALL}, CPU)
    backend.load_transformer(True)
    assert backend.add_lora(4, 4.0, r"block\.layers\.\d+\.attn\.(linear_qkv|linear_proj)\.proj(_\d+)?, attn.linear_proj, video_in", AdapterSpec("LoRA"))


def test_length_of_a_clip() -> None:
    cfg = Magi2Config()
    assert latent_lengths(cfg, 3.28, 12.5) == (11, 142) and latent_lengths(cfg, 5.2, 12.5) == (17, 224)
    assert latent_lengths(cfg, 3.28, 25.0) == (21, 142) and latent_lengths(cfg, 10.0, 25.0) == (63, 431)
