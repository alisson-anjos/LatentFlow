from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch import nn

from latentflow.models.common.lora import inject_lora, load_lora, matching_linears, save_lora
from latentflow.models.minimax_h3 import video_sequence as sequence
from latentflow.models.minimax_h3.video_patches import FlexPatch
from latentflow.training.backends import minimax_h3_video as h3_mod


class _TinyH3Block(nn.Module):
    def __init__(self, width: int = 16) -> None:
        super().__init__()
        self.attn = SimpleNamespace()
        self.attn = nn.Module()
        self.attn.qkv_proj = nn.Linear(width, width * 3)
        self.attn.out_proj = nn.Linear(width, width)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(width, width * 2)
        self.mlp.fc2 = nn.Linear(width * 2, width)


class _TinyRefinerModel(nn.Module):
    def __init__(self, width: int = 16) -> None:
        super().__init__()
        self.video_patch_proj = nn.Linear(96, width)
        self.final_layer = nn.Module()
        self.final_layer.video_out = nn.Linear(width, 96)
        self.token_refiner = nn.Module()
        self.token_refiner.blocks = nn.ModuleList([_TinyH3Block(width)])
        self.blocks = nn.ModuleList([_TinyH3Block(width), _TinyH3Block(width)])


def test_exclude_prefixes_freezes_token_refiner() -> None:
    model = _TinyRefinerModel()
    all_names = matching_linears(model, h3_mod.DEFAULT_TARGETS)
    assert any(n.startswith("token_refiner.") for n in all_names)
    assert any(n.startswith("blocks.") for n in all_names)

    kept = matching_linears(model, h3_mod.DEFAULT_TARGETS, exclude_prefixes=("token_refiner.",))
    assert not any(n.startswith("token_refiner.") for n in kept)
    assert len(kept) == 8  # 2 blocks * 4 linears

    inject_lora(model, h3_mod.DEFAULT_TARGETS, rank=4, alpha=4.0, exclude_prefixes=("token_refiner.",))
    for name, module in model.named_modules():
        if name.startswith("token_refiner."):
            assert not hasattr(module, "lora_A")
            assert not hasattr(module, "down")


def test_load_lora_warm_start_ignores_extra_token_refiner_keys(tmp_path: Path) -> None:
    src = _TinyRefinerModel()
    inject_lora(src, h3_mod.DEFAULT_TARGETS, rank=4, alpha=4.0)
    flex_src = FlexPatch(16, fine="1x4x4", coarse="none", level_embedding=True)
    flex_src.init_from(src.video_patch_proj, src.final_layer.video_out)
    src.flex_patch = flex_src
    ckpt = tmp_path / "v5_like.safetensors"
    save_lora(src, ckpt)

    dst = _TinyRefinerModel()
    inject_lora(dst, h3_mod.DEFAULT_TARGETS, rank=4, alpha=4.0, exclude_prefixes=("token_refiner.",))
    flex_dst = FlexPatch(16, fine="1x4x4", coarse="none", level_embedding=True)
    flex_dst.init_from(dst.video_patch_proj, dst.final_layer.video_out)
    dst.flex_patch = flex_dst

    loaded = load_lora(dst, ckpt)
    assert loaded == 8  # only blocks.0 and blocks.1 loaded; token_refiner skipped cleanly


def _make_fake_backend(monkeypatch) -> h3_mod.MiniMaxH3VideoBackend:
    backend = object.__new__(h3_mod.MiniMaxH3VideoBackend)
    backend.mode = "ref2va"
    backend.name = "MiniMax-H3-Video-Ref2VA"
    backend.params = {"is_edit_training": False}
    backend.local_mode = False
    backend.patch_plan = {
        "fine_patch": "1x4x4",
        "coarse_patch": "none",
        "conditioning_mix": "mixed_t2v_fl2va_ref2va",
    }

    fake_frames = [
        Image.fromarray(np.full((448, 768, 3), (i * 5) % 255, dtype=np.uint8)) for i in range(39)
    ]
    monkeypatch.setattr(h3_mod, "load_clip", lambda *a, **kw: fake_frames)
    monkeypatch.setattr(h3_mod, "load_audio", lambda *a, **kw: None)
    monkeypatch.setattr(backend, "encode_frames", lambda frames: torch.zeros(1, 24, 12, 28, 48))
    monkeypatch.setattr(backend, "encode_image", lambda img: torch.zeros(1, 24, 1, img.size[1] // 16, img.size[0] // 16))
    monkeypatch.setattr(backend, "_sound", lambda wave, steps=None: torch.zeros(2, 32, steps or 65))
    captured_segments: list[list] = []

    def fake_prompt(segments):
        captured_segments.append(list(segments))
        return {"embeds": torch.zeros(4, 5120), "tags": torch.ones(4, dtype=torch.long)}

    monkeypatch.setattr(backend, "_prompt", fake_prompt)
    monkeypatch.setattr(h3_mod.video_text, "prepare", lambda img, max_px: ("IMG", img.size))
    backend._captured_segments = captured_segments  # type: ignore[attr-defined]
    return backend


def _fake_item(stem: str):
    return SimpleNamespace(
        path=Path(f"/tmp/{stem}.mp4"),
        fps=24,
        frames=39,
        bucket=(768, 448),
        start=0.0,
        muted=True,
        audio_path=None,
        guides=(),
        video_transform=lambda guides=False: (lambda img: img),
    )


def test_mixed_conditioning_modes(monkeypatch) -> None:
    backend = _make_fake_backend(monkeypatch)

    _, _, refs_t2v, _ = backend.encode_item(_fake_item("t2v__clip1"), "A waterfall.")
    assert refs_t2v == []
    assert backend._captured_segments[-1] == ["A waterfall."]

    _, _, refs_fl, _ = backend.encode_item(_fake_item("fl2va__clip1"), "A waterfall.")
    assert len(refs_fl) == 1
    assert isinstance(refs_fl[0]["guide"], sequence.Guide)
    assert refs_fl[0]["guide"].frame == 0 and refs_fl[0]["guide"].steps == 1
    assert "<Picture 1>: " in backend._captured_segments[-1]

    _, _, refs_ref, _ = backend.encode_item(_fake_item("ref2va__clip1"), "A waterfall.")
    assert len(refs_ref) == 1
    assert isinstance(refs_ref[0]["ref"], sequence.Reference)
    assert refs_ref[0]["ref"].kind == "image"
    assert "<Picture 1>: " in backend._captured_segments[-1]
    assert any(isinstance(s, str) and "<Picture 1>" in s and "A waterfall." in s for s in backend._captured_segments[-1])

    # Verify both natural and official H3-Context-IR structured Ref2VA prompts appear across stems
    ref_prompts = []
    for i in range(12):
        backend.encode_item(_fake_item(f"ref2va__mix_{i}"), "A modern hallway.")
        text_parts = [s for s in backend._captured_segments[-1] if isinstance(s, str) and "A modern hallway." in s]
        assert len(text_parts) == 1
        ref_prompts.append(text_parts[0])
    assert any(p.startswith("Featuring the subject and scene from <Picture 1>.") for p in ref_prompts)
    assert any(
        "subject_definitions:" in p and "<Subject 1>" in p and "detailed_description:" in p
        for p in ref_prompts
    )
    # Explicit <Picture 1> caption is kept verbatim
    backend.encode_item(_fake_item("ref2va__explicit"), "Custom <Picture 1> walking.")
    assert "Custom <Picture 1> walking." in backend._captured_segments[-1]

