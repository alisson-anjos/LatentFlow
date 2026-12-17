"""Cloneable architecture presets (real 2025-2026 model families) + safetensors header blueprint inference."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .blueprint import (
    ArchitectureBlueprint,
    BlockStackSpec,
    InputStemSpec,
    OutputHeadSpec,
)

SCALE_PRESETS: dict[str, tuple[float, float]] = {
    # (width_multiplier, depth_multiplier)
    "full": (1.0, 1.0),
    "medium (~300M)": (0.38, 0.50),
    "small (~100M)": (0.25, 0.35),
    "micro (~25M)": (0.15, 0.25),
    "nano (~5M)": (0.08, 0.15),
}


def _round_dim(val: float, heads: int = 8) -> int:
    step = max(64, heads * 16)
    return max(step, int(round(val / step) * step))


def _scale_blueprint(bp: ArchitectureBlueprint, scale_name: str) -> ArchitectureBlueprint:
    if scale_name not in SCALE_PRESETS or scale_name == "full":
        return bp
    w_mult, d_mult = SCALE_PRESETS[scale_name]
    data = bp.model_copy(deep=True)
    new_h = _round_dim(data.stem.hidden_size * w_mult, heads=8)
    data.stem.hidden_size = new_h
    if data.stem.cond_dim > 0:
        data.stem.cond_dim = min(data.stem.cond_dim, new_h)
    for st in data.stacks:
        st.num_layers = max(2, int(round(st.num_layers * d_mult)))
        st.hidden_size = _round_dim(st.hidden_size * w_mult, heads=8)
        st.num_heads = max(4, min(st.num_heads, st.hidden_size // 32))
        while st.hidden_size % st.num_heads != 0 and st.num_heads > 1:
            st.num_heads -= 1
        st.num_kv_heads = max(1, min(st.num_kv_heads, st.num_heads))
        while st.num_heads % st.num_kv_heads != 0 and st.num_kv_heads > 1:
            st.num_kv_heads -= 1
    data.name = f"{bp.name}_{scale_name.split()[0]}"
    return data


CLONE_PRESET_NAMES: list[str] = [
    "FLUX.2 / FLUX.1 (MMDiT Dual + Single Stream)",
    "MiniMax-H3-Image (33B 50L 24ch DiT)",
    "MOSS-Image (5.1B 42L 32ch Single-Stream DiT)",
    "Ideogram 4 (12B 34L 32ch Single-Stream DiT)",
    "Qwen-Image-2.1 (7B 32L 64ch RGBA MMDiT)",
    "Z-Image / Lumina2 (Single-Stream DiT)",
    "MiniMax-H3 Omni (3D Video + 1D Audio Joint DiT)",
    "MiniMax-H3 (3D Video DiT)",
    "LTX-2.5 (22B 3D Video + Audio Omni DiT)",
    "Wan 2.2 (3D Video DiT + CrossAttn)",
    "Head-Swap / Edit DiT (Guide+Target 2D DiT)",
    "Mini Audio DiT (1D Flow-Matching Audio)",
    "Qwen4-35B-A3B (Hybrid Linear+Full Attn MoE LLM)",
    "Qwen3 (GQA Dense LLM)",
    "SDXL (Residual UNet 2D)",
    "KL-VAE / Latent Upscaler (Conv2D Autoencoder)",
]


def clone_preset_blueprint(preset_name: str, scale: str = "micro (~25M)") -> ArchitectureBlueprint:
    """Return a clean, editable ArchitectureBlueprint cloned from a well-known modern architecture."""
    if preset_name.startswith("FLUX"):
        bp = ArchitectureBlueprint(
            name="FLUX_MMDiT_Clone",
            source_preset=preset_name,
            modality="image_dit",
            stem=InputStemSpec(
                stem_type="patch_embed_2d", in_channels=16, patch_size=2,
                hidden_size=3072, cond_dim=4096, pos_encoding="rope_2d",
                sample_height=64, sample_width=64,
            ),
            stacks=[
                BlockStackSpec(
                    name="double_blocks", block_type="mmdit_block", num_layers=19,
                    hidden_size=3072, num_heads=24, num_kv_heads=24,
                    attention_type="mha", ffn_type="swiglu", mlp_ratio=4.0,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
                BlockStackSpec(
                    name="single_blocks", block_type="dit_block", num_layers=38,
                    hidden_size=3072, num_heads=24, num_kv_heads=24,
                    attention_type="mha", ffn_type="swiglu", mlp_ratio=4.0,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
            ],
            head=OutputHeadSpec(head_type="unpatchify_2d", out_channels=16, patch_size=2, objective="flow_matching"),
        )
    elif preset_name.startswith("MiniMax-H3-Image"):
        bp = ArchitectureBlueprint(
            name="MiniMaxH3_Image_Clone",
            source_preset=preset_name,
            modality="image_dit",
            stem=InputStemSpec(
                stem_type="patch_embed_2d", in_channels=24, patch_size=2,
                hidden_size=5376, cond_dim=5120, pos_encoding="rope_2d",
                sample_height=64, sample_width=64,
            ),
            stacks=[
                BlockStackSpec(
                    name="h3_image_blocks", block_type="dit_block", num_layers=50,
                    hidden_size=5376, num_heads=42, num_kv_heads=42,
                    attention_type="cross_attn", ffn_type="swiglu", mlp_ratio=4.0,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
            ],
            head=OutputHeadSpec(head_type="unpatchify_2d", out_channels=24, patch_size=2, objective="flow_matching"),
        )
    elif preset_name.startswith("MOSS-Image"):
        bp = ArchitectureBlueprint(
            name="MOSS_Image_Clone",
            source_preset=preset_name,
            modality="image_dit",
            stem=InputStemSpec(
                stem_type="patch_embed_2d", in_channels=32, patch_size=2,
                hidden_size=3072, cond_dim=4096, pos_encoding="rope_2d",
                sample_height=64, sample_width=64,
            ),
            stacks=[
                BlockStackSpec(
                    name="moss_single_blocks", block_type="dit_block", num_layers=42,
                    hidden_size=3072, num_heads=24, num_kv_heads=24,
                    attention_type="mha", ffn_type="swiglu", mlp_ratio=4.0,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
            ],
            head=OutputHeadSpec(head_type="unpatchify_2d", out_channels=32, patch_size=2, objective="flow_matching"),
        )
    elif preset_name.startswith("Ideogram 4"):
        bp = ArchitectureBlueprint(
            name="Ideogram4_Clone",
            source_preset=preset_name,
            modality="image_dit",
            stem=InputStemSpec(
                stem_type="patch_embed_2d", in_channels=32, patch_size=2,
                hidden_size=4096, cond_dim=4096, pos_encoding="rope_2d",
                sample_height=64, sample_width=64,
            ),
            stacks=[
                BlockStackSpec(
                    name="ideogram4_blocks", block_type="dit_block", num_layers=34,
                    hidden_size=4096, num_heads=32, num_kv_heads=32,
                    attention_type="mha", ffn_type="swiglu", mlp_ratio=4.0,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
            ],
            head=OutputHeadSpec(head_type="unpatchify_2d", out_channels=32, patch_size=2, objective="flow_matching"),
        )
    elif preset_name.startswith("Qwen-Image-2.1"):
        bp = ArchitectureBlueprint(
            name="QwenImage21_RGBA_Clone",
            source_preset=preset_name,
            modality="image_dit",
            stem=InputStemSpec(
                stem_type="patch_embed_2d", in_channels=64, patch_size=2,
                hidden_size=3072, cond_dim=3584, pos_encoding="rope_2d",
                sample_height=64, sample_width=64,
            ),
            stacks=[
                BlockStackSpec(
                    name="qwen_mmdit_blocks", block_type="mmdit_block", num_layers=32,
                    hidden_size=3072, num_heads=24, num_kv_heads=24,
                    attention_type="mha", ffn_type="swiglu", mlp_ratio=4.0,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
            ],
            head=OutputHeadSpec(head_type="unpatchify_2d", out_channels=64, patch_size=2, objective="flow_matching"),
        )
    elif preset_name.startswith("LTX-2.5"):
        bp = ArchitectureBlueprint(
            name="LTX25_OmniAV_Clone",
            source_preset=preset_name,
            modality="omni_av_dit",
            stem=InputStemSpec(
                stem_type="patch_embed_3d", in_channels=128, patch_size=1, temporal_patch_size=1,
                audio_channels=16, audio_patch_size=2, sample_audio_len=64,
                hidden_size=4096, cond_dim=4096, pos_encoding="rope_3d",
                sample_frames=4, sample_height=16, sample_width=16,
            ),
            stacks=[
                BlockStackSpec(
                    name="ltx25_blocks", block_type="dit_block", num_layers=48,
                    hidden_size=4096, num_heads=32, num_kv_heads=32,
                    attention_type="cross_attn", ffn_type="geglu", mlp_ratio=4.0,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
            ],
            head=OutputHeadSpec(
                head_type="unpatchify_3d", out_channels=128, audio_channels=16,
                patch_size=1, temporal_patch_size=1, audio_patch_size=2, objective="flow_matching",
            ),
        )
    elif preset_name.startswith("Z-Image"):
        bp = ArchitectureBlueprint(
            name="ZImage_DiT_Clone",
            source_preset=preset_name,
            modality="image_dit",
            stem=InputStemSpec(
                stem_type="patch_embed_2d", in_channels=16, patch_size=2,
                hidden_size=3840, cond_dim=2560, pos_encoding="rope_2d",
                sample_height=64, sample_width=64,
            ),
            stacks=[
                BlockStackSpec(
                    name="dit_layers", block_type="dit_block", num_layers=30,
                    hidden_size=3840, num_heads=30, num_kv_heads=30,
                    attention_type="mha", ffn_type="swiglu", mlp_ratio=2.67,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
            ],
            head=OutputHeadSpec(head_type="unpatchify_2d", out_channels=16, patch_size=2, objective="flow_matching"),
        )
    elif preset_name.startswith("MiniMax-H3 Omni"):
        bp = ArchitectureBlueprint(
            name="MiniMaxH3_OmniAV_Clone",
            source_preset=preset_name,
            modality="omni_av_dit",
            stem=InputStemSpec(
                stem_type="patch_embed_3d", in_channels=24, patch_size=2, temporal_patch_size=1,
                audio_channels=16, audio_patch_size=2, sample_audio_len=64,
                hidden_size=5376, cond_dim=5120, pos_encoding="rope_3d",
                sample_frames=4, sample_height=32, sample_width=32,
            ),
            stacks=[
                BlockStackSpec(
                    name="omni_av_blocks", block_type="dit_block", num_layers=50,
                    hidden_size=5376, num_heads=42, num_kv_heads=42,
                    attention_type="cross_attn", ffn_type="swiglu", mlp_ratio=4.0,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
            ],
            head=OutputHeadSpec(
                head_type="unpatchify_3d", out_channels=24, audio_channels=16,
                patch_size=2, temporal_patch_size=1, audio_patch_size=2, objective="flow_matching",
            ),
        )
    elif preset_name.startswith("MiniMax-H3"):
        bp = ArchitectureBlueprint(
            name="MiniMaxH3_VideoDiT_Clone",
            source_preset=preset_name,
            modality="video_dit",
            stem=InputStemSpec(
                stem_type="patch_embed_3d", in_channels=24, patch_size=2, temporal_patch_size=1,
                hidden_size=5376, cond_dim=5120, pos_encoding="rope_3d",
                sample_frames=8, sample_height=32, sample_width=32,
            ),
            stacks=[
                BlockStackSpec(
                    name="omni_blocks", block_type="dit_block", num_layers=50,
                    hidden_size=5376, num_heads=42, num_kv_heads=42,
                    attention_type="cross_attn", ffn_type="swiglu", mlp_ratio=4.0,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
            ],
            head=OutputHeadSpec(head_type="unpatchify_3d", out_channels=24, patch_size=2, temporal_patch_size=1, objective="flow_matching"),
        )
    elif preset_name.startswith("Head-Swap"):
        bp = ArchitectureBlueprint(
            name="HeadSwap_EditDiT",
            source_preset=preset_name,
            modality="image_dit",
            stem=InputStemSpec(
                stem_type="patch_embed_2d", in_channels=16, guide_channels=16, patch_size=2,
                hidden_size=1536, cond_dim=1024, pos_encoding="rope_2d",
                sample_height=32, sample_width=32,
            ),
            stacks=[
                BlockStackSpec(
                    name="edit_mmdit_blocks", block_type="mmdit_block", num_layers=8,
                    hidden_size=1536, num_heads=12, num_kv_heads=12,
                    attention_type="mha", ffn_type="swiglu", mlp_ratio=4.0,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
                BlockStackSpec(
                    name="edit_single_blocks", block_type="dit_block", num_layers=12,
                    hidden_size=1536, num_heads=12, num_kv_heads=12,
                    attention_type="mha", ffn_type="swiglu", mlp_ratio=4.0,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
            ],
            head=OutputHeadSpec(head_type="unpatchify_2d", out_channels=16, patch_size=2, objective="flow_matching"),
        )
    elif preset_name.startswith("Mini Audio"):
        bp = ArchitectureBlueprint(
            name="MiniAudio_DiT",
            source_preset=preset_name,
            modality="audio_dit",
            stem=InputStemSpec(
                stem_type="patch_embed_1d", in_channels=16, audio_channels=16, audio_patch_size=2,
                sample_audio_len=64, hidden_size=1024, cond_dim=1024, pos_encoding="rope_1d",
            ),
            stacks=[
                BlockStackSpec(
                    name="audio_dit_blocks", block_type="dit_block", num_layers=16,
                    hidden_size=1024, num_heads=8, num_kv_heads=8,
                    attention_type="cross_attn", ffn_type="swiglu", mlp_ratio=4.0,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
            ],
            head=OutputHeadSpec(head_type="unpatchify_1d", out_channels=16, audio_patch_size=2, objective="flow_matching"),
        )
    elif preset_name.startswith("Wan"):
        bp = ArchitectureBlueprint(
            name="Wan22_VideoDiT_Clone",
            source_preset=preset_name,
            modality="video_dit",
            stem=InputStemSpec(
                stem_type="patch_embed_3d", in_channels=16, patch_size=2, temporal_patch_size=1,
                hidden_size=5120, cond_dim=4096, pos_encoding="rope_3d",
                sample_frames=8, sample_height=32, sample_width=32,
            ),
            stacks=[
                BlockStackSpec(
                    name="video_blocks", block_type="dit_block", num_layers=40,
                    hidden_size=5120, num_heads=40, num_kv_heads=40,
                    attention_type="cross_attn", ffn_type="geglu", mlp_ratio=2.7,
                    norm_type="rmsnorm", qk_norm=True, modulation="adaln_zero",
                ),
            ],
            head=OutputHeadSpec(head_type="unpatchify_3d", out_channels=16, patch_size=2, temporal_patch_size=1, objective="flow_matching"),
        )
    elif preset_name.startswith("Qwen4"):
        bp = ArchitectureBlueprint(
            name="Qwen4_HybridMoE_Clone",
            source_preset=preset_name,
            modality="llm",
            stem=InputStemSpec(
                stem_type="token_embed", vocab_size=32768, hidden_size=2048,
                cond_dim=0, pos_encoding="rope_1d", max_seq_len=4096,
            ),
            stacks=[
                BlockStackSpec(
                    name="hybrid_moe_layers", block_type="hybrid_block", num_layers=40,
                    hidden_size=2048, num_heads=16, num_kv_heads=4,
                    attention_type="gqa", ffn_type="moe", mlp_ratio=2.0,
                    num_experts=8, top_k=2, shared_expert=True,
                    norm_type="rmsnorm", qk_norm=True, modulation="none",
                    hybrid_full_every=4,
                ),
            ],
            head=OutputHeadSpec(head_type="lm_head", vocab_size=32768, objective="next_token_ce"),
        )
    elif preset_name.startswith("Qwen3"):
        bp = ArchitectureBlueprint(
            name="Qwen3_GQA_Clone",
            source_preset=preset_name,
            modality="llm",
            stem=InputStemSpec(
                stem_type="token_embed", vocab_size=32768, hidden_size=4096,
                cond_dim=0, pos_encoding="rope_1d", max_seq_len=4096,
            ),
            stacks=[
                BlockStackSpec(
                    name="decoder_layers", block_type="decoder_block", num_layers=36,
                    hidden_size=4096, num_heads=32, num_kv_heads=8,
                    attention_type="gqa", ffn_type="swiglu", mlp_ratio=3.0,
                    norm_type="rmsnorm", qk_norm=True, modulation="none",
                ),
            ],
            head=OutputHeadSpec(head_type="lm_head", vocab_size=32768, objective="next_token_ce"),
        )
    elif preset_name.startswith("SDXL"):
        bp = ArchitectureBlueprint(
            name="SDXL_UNet_Clone",
            source_preset=preset_name,
            modality="unet",
            stem=InputStemSpec(
                stem_type="conv_in_2d", in_channels=4, hidden_size=320,
                cond_dim=0, pos_encoding="none", sample_height=64, sample_width=64,
            ),
            stacks=[
                BlockStackSpec(name="down_blocks", block_type="unet_resblock", num_layers=4, hidden_size=320, modulation="none"),
                BlockStackSpec(name="mid_blocks", block_type="unet_resblock", num_layers=4, hidden_size=640, modulation="none"),
                BlockStackSpec(name="up_blocks", block_type="unet_resblock", num_layers=4, hidden_size=320, modulation="none"),
            ],
            head=OutputHeadSpec(head_type="conv_out_2d", out_channels=4, objective="epsilon"),
        )
    else:
        bp = ArchitectureBlueprint(
            name="Conv2D_VAE_Clone",
            source_preset=preset_name,
            modality="vae",
            stem=InputStemSpec(
                stem_type="conv_in_2d", in_channels=16, hidden_size=256,
                cond_dim=0, pos_encoding="none", sample_height=32, sample_width=32,
            ),
            stacks=[
                BlockStackSpec(name="encoder_blocks", block_type="unet_resblock", num_layers=4, hidden_size=256, modulation="none"),
                BlockStackSpec(name="decoder_blocks", block_type="unet_resblock", num_layers=4, hidden_size=256, modulation="none"),
            ],
            head=OutputHeadSpec(head_type="conv_out_2d", out_channels=16, objective="reconstruction_l1_mse"),
        )

    return _scale_blueprint(bp, scale)


def infer_blueprint_from_safetensors(path: str | Path, scale: str = "full") -> ArchitectureBlueprint:
    """Zero-VRAM header inspection of ANY .safetensors checkpoint -> editable ArchitectureBlueprint."""
    from safetensors import safe_open

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {p}")

    shapes: dict[str, tuple[int, ...]] = {}
    meta: dict[str, str] = {}
    with safe_open(str(p), framework="pt", device="cpu") as sf:
        meta = dict(sf.metadata() or {})
        if "lf_architect_blueprint" in meta:
            bp = ArchitectureBlueprint.model_validate(json.loads(meta["lf_architect_blueprint"]))
            return _scale_blueprint(bp, scale)
        for k in sf.keys():
            shapes[k] = tuple(sf.get_slice(k).get_shape())

    keys = list(shapes.keys())
    lower_joined = " ".join(keys[:200]).lower()

    # Detect LLM vs MMDiT vs Video DiT vs Image DiT vs UNet
    layer_nums = [int(m.group(1)) for k in keys for m in [re.search(r"(?:layers|blocks|double_blocks|single_blocks)\.(\d+)\.", k)] if m]
    n_layers = (max(layer_nums) + 1) if layer_nums else 8

    is_llm = any("embed_tokens" in k or "lm_head" in k for k in keys)
    is_mmdit = any("double_blocks" in k for k in keys)
    is_moe = any("experts" in k for k in keys)
    is_hybrid = any("linear_attn" in k for k in keys)

    if is_llm:
        emb_k = next((k for k in keys if "embed_tokens.weight" in k), None)
        vocab, hidden = (shapes[emb_k][0], shapes[emb_k][1]) if emb_k and len(shapes[emb_k]) == 2 else (32768, 1024)
        bp = ArchitectureBlueprint(
            name=f"{p.stem}_clone",
            source_preset=f"safetensors:{p.name}",
            modality="llm",
            stem=InputStemSpec(stem_type="token_embed", vocab_size=int(vocab), hidden_size=int(hidden), cond_dim=0, pos_encoding="rope_1d"),
            stacks=[
                BlockStackSpec(
                    name="inferred_layers",
                    block_type="hybrid_block" if is_hybrid else "decoder_block",
                    num_layers=n_layers,
                    hidden_size=int(hidden),
                    num_heads=max(4, int(hidden) // 128),
                    num_kv_heads=max(1, int(hidden) // 512),
                    attention_type="gqa",
                    ffn_type="moe" if is_moe else "swiglu",
                    num_experts=8 if is_moe else 0,
                    top_k=2,
                    shared_expert=True,
                    modulation="none",
                )
            ],
            head=OutputHeadSpec(head_type="lm_head", vocab_size=int(vocab), objective="next_token_ce"),
        )
        return _scale_blueprint(bp, scale)

    # Diffusion / DiT / UNet
    hidden = 1024
    for k, sh in shapes.items():
        if ("q_proj.weight" in k or "to_q.weight" in k or "img_attn.qkv.weight" in k) and len(sh) == 2:
            hidden = int(sh[1])
            break
    is_3d = any(len(sh) == 5 for sh in shapes.values())
    in_ch = 16
    for k, sh in shapes.items():
        if ("patch_embed" in k or "x_embedder" in k or "conv_in" in k) and len(sh) in (2, 4, 5):
            in_ch = int(sh[1]) if len(sh) in (4, 5) else max(4, int(sh[1]) // 4)
            break

    if "conv_in" in lower_joined and not is_mmdit:
        bp = ArchitectureBlueprint(
            name=f"{p.stem}_clone",
            source_preset=f"safetensors:{p.name}",
            modality="unet",
            stem=InputStemSpec(stem_type="conv_in_2d", in_channels=in_ch, hidden_size=min(hidden, 512), cond_dim=0, pos_encoding="none"),
            stacks=[BlockStackSpec(name="unet_blocks", block_type="unet_resblock", num_layers=max(4, min(n_layers, 16)), hidden_size=min(hidden, 512), modulation="none")],
            head=OutputHeadSpec(head_type="conv_out_2d", out_channels=in_ch, objective="epsilon"),
        )
        return _scale_blueprint(bp, scale)

    convs = {k: sh for k, sh in shapes.items() if len(sh) == 4}
    has_attention = any(t in k for k in keys for t in ("q_proj", "to_q", "qkv", "attn", "attention"))
    if convs and not has_attention:
        # a plain convolutional network (ResNet / ConvNeXt style, for example a keypoint or motion extractor):
        # no exact block type, so the closest editable layout is convolutional residual blocks of its widest width
        first = next(iter(convs.values()))
        width = max(sh[0] for sh in convs.values() if sh[1] > 1) if any(sh[1] > 1 for sh in convs.values()) else int(first[0])
        blocks = {m.group(1) for k in convs for m in [re.match(r"^(.*\.\d+\.\d+)\.", k)] if m}
        bp = ArchitectureBlueprint(
            name=f"{p.stem}_clone",
            source_preset=f"safetensors:{p.name}",
            modality="unet",
            stem=InputStemSpec(stem_type="conv_in_2d", in_channels=int(first[1]), hidden_size=int(width), cond_dim=0,
                               pos_encoding="none"),
            stacks=[BlockStackSpec(name="conv_blocks", block_type="unet_resblock", num_layers=max(1, len(blocks) or n_layers),
                                   hidden_size=int(width), attention_type="none", ffn_type="mlp", norm_type="layernorm",
                                   qk_norm=False, modulation="none")],
            head=OutputHeadSpec(head_type="conv_out_2d", out_channels=int(first[1]), objective="reconstruction_l1_mse"),
        )
        bp = _fit_width_to_params(bp, sum(math.prod(sh) for sh in shapes.values()), int(width))
        return _scale_blueprint(bp, scale)

    bp = ArchitectureBlueprint(
        name=f"{p.stem}_clone",
        source_preset=f"safetensors:{p.name}",
        modality="video_dit" if is_3d else "image_dit",
        stem=InputStemSpec(
            stem_type="patch_embed_3d" if is_3d else "patch_embed_2d",
            in_channels=in_ch,
            patch_size=2,
            temporal_patch_size=1,
            hidden_size=hidden,
            cond_dim=hidden,
            pos_encoding="rope_3d" if is_3d else "rope_2d",
            sample_frames=4 if is_3d else 1,
            sample_height=32,
            sample_width=32,
        ),
        stacks=[
            BlockStackSpec(
                name="inferred_blocks",
                block_type="mmdit_block" if is_mmdit else "dit_block",
                num_layers=n_layers,
                hidden_size=hidden,
                num_heads=max(4, hidden // 128),
                num_kv_heads=max(4, hidden // 128),
                attention_type="mha",
                ffn_type="moe" if is_moe else "swiglu",
                modulation="adaln_zero",
            )
        ],
        head=OutputHeadSpec(
            head_type="unpatchify_3d" if is_3d else "unpatchify_2d",
            out_channels=in_ch,
            patch_size=2,
            temporal_patch_size=1,
            objective="flow_matching",
        ),
    )
    stacks = _stacks_from_structure(bp, shapes, is_mmdit, is_moe)
    if stacks:
        # only when the runs of repeated blocks are most of the model; otherwise the old single stack stays
        base = bp.model_copy(deep=True)
        base.stacks = stacks
        from .blueprint import inspect_blueprint

        real = sum(math.prod(sh) for sh in shapes.values())
        if abs(inspect_blueprint(base)["total_params"] - real) < abs(inspect_blueprint(bp)["total_params"] - real) \
                and inspect_blueprint(base)["total_params"] >= 0.5 * real:
            bp.stacks = stacks
    return _scale_blueprint(bp, scale)


def _repeat_groups(node: dict[str, Any]) -> list[dict[str, Any]]:
    """The outermost runs of identical numbered blocks in an exact module tree, in model order."""
    if node.get("repeat", 1) > 1:
        return [node]
    found: list[dict[str, Any]] = []
    for child in node.get("children", []):
        found.extend(_repeat_groups(child))
    return found


def _stacks_from_structure(bp: ArchitectureBlueprint, shapes: dict[str, tuple[int, ...]], is_mmdit: bool,
                           is_moe: bool) -> list[BlockStackSpec]:
    """One block stack per run of repeated blocks in the file (for example FLUX's double and single blocks), with the
    width of its linear layers and the MLP ratio whose estimate is closest to the run's real parameter count."""
    from collections import Counter

    from .blueprint import inspect_blueprint
    from .module_tree import build_tree

    stacks: list[BlockStackSpec] = []
    base = bp.model_copy(deep=True)
    base.stacks = []
    empty = inspect_blueprint(base)["total_params"]
    for group in _repeat_groups(build_tree(shapes)):
        if group["params"] <= 0:
            continue
        prefix = group["path"].rsplit(".", 1)[0] + "."
        index = group["name"].split("–")[0]
        own = {k[len(prefix):]: sh for k, sh in shapes.items() if k.startswith(f"{prefix}{index}.")}
        widths = Counter(int(sh[1]) for sh in own.values() if len(sh) == 2)
        if not widths:
            continue
        hidden = widths.most_common(1)[0][0]
        names = " ".join(own).lower()
        double = is_mmdit and ("double" in prefix.lower() or ("img" in names and "txt" in names))
        has_attention = any(t in names for t in ("attn", "attention", "q_proj", "to_q", "qkv"))
        stack = BlockStackSpec(
            name=prefix.rstrip(".").rsplit(".", 1)[-1], block_type="mmdit_block" if double else "dit_block",
            num_layers=int(group["repeat"]), hidden_size=hidden, num_heads=max(1, hidden // 128),
            num_kv_heads=max(1, hidden // 128), attention_type="mha" if has_attention else "none",
            ffn_type="moe" if is_moe else "swiglu",
            modulation="adaln_zero" if any(t in names for t in ("modulation", "adaln", "ada_ln")) else "none")
        best, best_gap = stack, None
        for step in range(1, 33):  # MLP ratio 0.25 … 8
            trial = stack.model_copy(update={"mlp_ratio": step / 4})
            base.stacks = [trial]
            gap = abs(inspect_blueprint(base)["total_params"] - empty - group["params"] * group["repeat"])
            if best_gap is None or gap < best_gap:
                best, best_gap = trial, gap
        stacks.append(best)
    return stacks


def _fit_width_to_params(bp: ArchitectureBlueprint, real_params: int, widest: int) -> ArchitectureBlueprint:
    """The width (a multiple of 64, at most the widest layer) whose estimated size is closest to the file's."""
    from .blueprint import inspect_blueprint

    best, best_gap = bp, None
    for width in range(64, max(64, widest) + 1, 64):
        trial = bp.model_copy(deep=True)
        trial.stem.hidden_size = width
        trial.stacks[0].hidden_size = width
        gap = abs(inspect_blueprint(trial)["total_params_m"] * 1e6 - real_params)
        if best_gap is None or gap < best_gap:
            best, best_gap = trial, gap
    return best


def describe_safetensors(path: str | Path) -> dict[str, Any]:
    """What the file really holds (header only, zero VRAM): tensor count, parameter count, and whether it carries an
    exact LatentFlow blueprint. Anything else is inferred from tensor names and shapes, so its layout is approximate."""
    from safetensors import safe_open

    p = Path(path)
    total = 0
    with safe_open(str(p), framework="pt", device="cpu") as sf:
        exact = "lf_architect_blueprint" in (sf.metadata() or {})
        keys = list(sf.keys())
        for k in keys:
            count = 1
            for dim in sf.get_slice(k).get_shape():
                count *= int(dim)
            total += count
    return {"file": p.name, "tensors": len(keys), "params_m": round(total / 1e6, 2), "exact": exact}
