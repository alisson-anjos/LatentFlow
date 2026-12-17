"""Modular neural architecture blueprint schema and static analyzer (100% pure PyTorch, zero external ML libs)."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


ModalityType = Literal["image_dit", "video_dit", "audio_dit", "omni_av_dit", "llm", "unet", "vae", "world_model"]
StemType = Literal["patch_embed_2d", "patch_embed_3d", "patch_embed_1d", "token_embed", "conv_in_2d", "sensor_embed"]
PosEncType = Literal["rope_1d", "rope_2d", "rope_3d", "sinusoidal", "learned", "none"]
BlockType = Literal["dit_block", "mmdit_block", "decoder_block", "hybrid_block", "unet_resblock"]
AttentionType = Literal["mha", "gqa", "linear_attn", "cross_attn", "none"]
FFNType = Literal["swiglu", "geglu", "mlp", "moe"]
NormType = Literal["rmsnorm", "layernorm"]
ModulationType = Literal["adaln_zero", "cross_attn", "none"]
HeadType = Literal["unpatchify_2d", "unpatchify_3d", "unpatchify_1d", "lm_head", "conv_out_2d", "latent_predictor"]
ObjectiveType = Literal["flow_matching", "v_prediction", "epsilon", "next_token_ce", "reconstruction_l1_mse", "jepa_sigreg"]


class InputStemSpec(BaseModel):
    stem_type: StemType = "patch_embed_2d"
    in_channels: int = 16
    guide_channels: int = 0
    patch_size: int = 2
    temporal_patch_size: int = 1
    audio_channels: int = 16
    audio_patch_size: int = 2
    sample_audio_len: int = 64
    vocab_size: int = 32768
    hidden_size: int = 512
    cond_dim: int = 512
    pos_encoding: PosEncType = "rope_2d"
    sample_height: int = 32
    sample_width: int = 32
    sample_frames: int = 1
    max_seq_len: int = 2048
    # world_model (agent JEPA) only: named sensor vectors per step, action size, context window, latent size
    sensors: str = "obs:64"
    sensor_patch: int = 128
    action_dim: int = 2
    context_len: int = 32
    latent_dim: int = 192
    plastic_memory: bool = False
    memory_units: int = 2048
    reflex_path: bool = True
    frozen: bool = False


class BlockStackSpec(BaseModel):
    name: str = "main_blocks"
    block_type: BlockType = "dit_block"
    num_layers: int = 8
    hidden_size: int = 512
    num_heads: int = 8
    num_kv_heads: int = 8
    attention_type: AttentionType = "mha"
    ffn_type: FFNType = "swiglu"
    mlp_ratio: float = 4.0
    num_experts: int = 8
    top_k: int = 2
    shared_expert: bool = True
    norm_type: NormType = "rmsnorm"
    qk_norm: bool = True
    modulation: ModulationType = "adaln_zero"
    hybrid_full_every: int = 4
    dropout: float = 0.0
    frozen: bool = False
    zero_init_residual: bool = False


class OutputHeadSpec(BaseModel):
    head_type: HeadType = "unpatchify_2d"
    out_channels: int = 16
    audio_channels: int = 16
    patch_size: int = 2
    temporal_patch_size: int = 1
    audio_patch_size: int = 2
    vocab_size: int = 32768
    objective: ObjectiveType = "flow_matching"
    # world_model only: prediction horizons, policy head, extra taught targets ('name:dim, ...')
    pred_horizon: int = 1
    policy_head: bool = True
    extra_heads: str = ""
    frozen: bool = False


class ArchitectureBlueprint(BaseModel):
    """Complete serializable specification of a modular neural network built in LatentFlow."""

    name: str = "CustomModel"
    source_preset: str = "custom"
    modality: ModalityType = "image_dit"
    stem: InputStemSpec = Field(default_factory=InputStemSpec)
    stacks: list[BlockStackSpec] = Field(default_factory=lambda: [BlockStackSpec()])
    head: OutputHeadSpec = Field(default_factory=OutputHeadSpec)

    def total_layers(self) -> int:
        return sum(s.num_layers for s in self.stacks)


def _ffn_params(hidden: int, mlp_ratio: float, ffn_type: FFNType, num_experts: int, shared_expert: bool) -> tuple[int, int]:
    """Return (total_params, active_params_per_token) for a single FFN block."""
    inner = max(64, int(round(hidden * mlp_ratio / 64.0) * 64))
    if ffn_type in ("swiglu", "geglu"):
        p = 3 * hidden * inner
        return p, p
    if ffn_type == "mlp":
        p = 2 * hidden * inner
        return p, p
    # MoE: router + N experts (+ optional shared expert)
    router = hidden * num_experts
    expert_inner = max(64, int(round(hidden * (mlp_ratio * 0.5) / 64.0) * 64))
    per_expert = 3 * hidden * expert_inner
    shared = 3 * hidden * inner if shared_expert else 0
    total = router + num_experts * per_expert + shared
    active = router + min(2, num_experts) * per_expert + shared
    return total, active


def _inspect_world_model(bp: ArchitectureBlueprint) -> dict[str, Any]:
    """World models are small: build the real module on the meta device and count exactly."""
    import torch
    from .world_model import WorldModelArchitecture, parse_sensors

    with torch.device("meta"):
        m = WorldModelArchitecture(bp)
    total = sum(p.numel() for p in m.parameters())
    frozen = 0
    st = bp.stem
    sensors = parse_sensors(st.sensors)
    trace = [f"Sensors {', '.join(f'{s.name}[{s.dim}]' for s in sensors)} -> {m.tokenizer.total_tokens} tokens + CLS, d={st.hidden_size}"]
    trace.append(f"Encoder {len(m.encoder)} blocks (bidirectional, per step) -> latent z [{st.latent_dim}] (SIGReg)")
    trace.append(f"Predictor {sum(len(s) for s in m.predictor)} blocks (causal over {st.context_len} steps) + action[{st.action_dim}] -> belief [{m.belief_dim}]")
    if m.memory is not None:
        trace.append(f"Plastic memory: {st.memory_units} Kenyon units, fast weights, learned dopamine")
    trace.append(f"Heads: dynamics -> z[t+1..t+{bp.head.pred_horizon}]" + (f", policy -> action[{st.action_dim}]" if m.policy is not None else "")
                 + "".join(f", {s.name}[{s.dim}]" for s in m.heads_spec) + f" ({bp.head.objective})")
    return {
        "name": bp.name, "modality": bp.modality, "source_preset": bp.source_preset, "total_layers": bp.total_layers(),
        "total_params": int(total), "total_params_m": round(total / 1e6, 2),
        "trainable_params": int(total - frozen), "trainable_params_m": round((total - frozen) / 1e6, 2),
        "frozen_params": int(frozen), "frozen_params_m": 0.0,
        "active_params": int(total), "active_params_m": round(total / 1e6, 2),
        "est_vram_train_gb": round(total * 16.0 / (1024 ** 3) + 1.0, 2),
        "est_vram_infer_gb": round(total * 2.0 / (1024 ** 3) + 0.2, 2),
        "shape_trace": trace,
    }


def inspect_blueprint(bp: ArchitectureBlueprint) -> dict[str, Any]:
    """Compute exact estimated parameter counts, active MoE params, shape trace, and VRAM budget."""
    if bp.modality == "world_model":
        return _inspect_world_model(bp)
    h = bp.stem.hidden_size
    total = 0
    active = 0
    frozen_total = 0
    trace: list[str] = []

    # Stem
    eff_in_ch = bp.stem.in_channels + max(0, bp.stem.guide_channels)
    if bp.stem.stem_type == "patch_embed_2d":
        p = eff_in_ch * (bp.stem.patch_size ** 2) * h + h
        total += p
        active += p
        gh = max(1, bp.stem.sample_height // max(1, bp.stem.patch_size))
        gw = max(1, bp.stem.sample_width // max(1, bp.stem.patch_size))
        g_note = f" (+{bp.stem.guide_channels}ch guide)" if bp.stem.guide_channels > 0 else ""
        trace.append(f"Input [B, {eff_in_ch}, {bp.stem.sample_height}, {bp.stem.sample_width}]{g_note} -> Patch2D [B, {gh * gw}, {h}]")
    elif bp.stem.stem_type == "patch_embed_3d":
        p = eff_in_ch * bp.stem.temporal_patch_size * (bp.stem.patch_size ** 2) * h + h
        if bp.modality == "omni_av_dit":
            p += bp.stem.audio_channels * bp.stem.audio_patch_size * h + h + 2 * h
        total += p
        active += p
        gt = max(1, bp.stem.sample_frames // max(1, bp.stem.temporal_patch_size))
        gh = max(1, bp.stem.sample_height // max(1, bp.stem.patch_size))
        gw = max(1, bp.stem.sample_width // max(1, bp.stem.patch_size))
        if bp.modality == "omni_av_dit":
            ga = max(1, bp.stem.sample_audio_len // max(1, bp.stem.audio_patch_size))
            trace.append(f"Omni Video [B, {eff_in_ch}, {bp.stem.sample_frames}, {bp.stem.sample_height}, {bp.stem.sample_width}] + Audio [B, {bp.stem.audio_channels}, {bp.stem.sample_audio_len}] -> Joint [B, {gt * gh * gw + ga}, {h}]")
        else:
            trace.append(f"Input [B, {eff_in_ch}, {bp.stem.sample_frames}, {bp.stem.sample_height}, {bp.stem.sample_width}] -> Patch3D [B, {gt * gh * gw}, {h}]")
    elif bp.stem.stem_type == "patch_embed_1d":
        p = eff_in_ch * bp.stem.audio_patch_size * h + h
        total += p
        active += p
        ga = max(1, bp.stem.sample_audio_len // max(1, bp.stem.audio_patch_size))
        trace.append(f"Audio [B, {eff_in_ch}, {bp.stem.sample_audio_len}] -> Patch1D [B, {ga}, {h}]")
    elif bp.stem.stem_type == "token_embed":
        p = bp.stem.vocab_size * h
        total += p
        active += p
        trace.append(f"Tokens [B, S] -> Embed [B, S, {h}]")
    else:
        p = eff_in_ch * h * 9 + h
        total += p
        active += p
        trace.append(f"Input [B, {eff_in_ch}, {bp.stem.sample_height}, {bp.stem.sample_width}] -> Conv2D [B, {h}, {bp.stem.sample_height}, {bp.stem.sample_width}]")

    # Timestep & conditioning projections for diffusion/flow models
    if bp.modality in ("image_dit", "video_dit", "audio_dit", "omni_av_dit", "unet"):
        t_proj = 256 * h + h * h
        c_proj = bp.stem.cond_dim * h + h if bp.stem.cond_dim > 0 else 0
        total += t_proj + c_proj
        active += t_proj + c_proj
    if bp.stem.frozen:
        frozen_total += total

    # Block stacks
    for idx, st in enumerate(bp.stacks):
        sh = st.hidden_size
        head_dim = max(16, sh // max(1, st.num_heads))
        kv_dim = head_dim * max(1, min(st.num_kv_heads, st.num_heads))
        if st.block_type == "unet_resblock":
            blk_total = 2 * (sh * sh * 9 + sh) + sh * sh
            blk_active = blk_total
        else:
            if st.attention_type == "none":
                attn_p = 0
            elif st.attention_type == "cross_attn":
                attn_p = (2 * sh * sh + 2 * sh * kv_dim) * 2
            else:
                attn_p = 2 * sh * sh + 2 * sh * kv_dim
            ffn_t, ffn_a = _ffn_params(sh, st.mlp_ratio, st.ffn_type, st.num_experts, st.shared_expert)
            mod_p = (6 * sh * sh) if st.modulation == "adaln_zero" else 0
            stream_mult = 2 if st.block_type == "mmdit_block" else 1
            blk_total = stream_mult * (attn_p + ffn_t + mod_p + 4 * sh)
            blk_active = stream_mult * (attn_p + ffn_a + mod_p + 4 * sh)
        stack_p = st.num_layers * blk_total
        total += stack_p
        active += st.num_layers * blk_active
        if st.frozen:
            frozen_total += stack_p
        f_tag = " [FROZEN]" if st.frozen else (" [CONTROL/ZERO-INIT]" if st.zero_init_residual else "")
        trace.append(f"Stack[{idx}] {st.num_layers}× {st.block_type} ({st.attention_type}/{st.ffn_type}, d={sh}, h={st.num_heads}){f_tag}")

    # Output head
    last_h = bp.stacks[-1].hidden_size if bp.stacks else h
    if bp.head.head_type == "unpatchify_2d":
        hp = last_h * (bp.head.out_channels * (bp.head.patch_size ** 2)) + last_h * 2
        trace.append(f"Head Unpatch2D -> [B, {bp.head.out_channels}, {bp.stem.sample_height}, {bp.stem.sample_width}] ({bp.head.objective})")
    elif bp.head.head_type == "unpatchify_3d":
        hp = last_h * (bp.head.out_channels * bp.head.temporal_patch_size * (bp.head.patch_size ** 2)) + last_h * 2
        if bp.modality == "omni_av_dit":
            hp += last_h * (bp.head.audio_channels * bp.head.audio_patch_size) + last_h
            trace.append(f"Omni Heads -> Video [B, {bp.head.out_channels}, {bp.stem.sample_frames}, {bp.stem.sample_height}, {bp.stem.sample_width}] + Audio [B, {bp.head.audio_channels}, {bp.stem.sample_audio_len}] ({bp.head.objective})")
        else:
            trace.append(f"Head Unpatch3D -> [B, {bp.head.out_channels}, {bp.stem.sample_frames}, {bp.stem.sample_height}, {bp.stem.sample_width}] ({bp.head.objective})")
    elif bp.head.head_type == "unpatchify_1d":
        hp = last_h * (bp.head.out_channels * bp.head.audio_patch_size) + last_h * 2
        trace.append(f"Head Unpatch1D -> Audio [B, {bp.head.out_channels}, {bp.stem.sample_audio_len}] ({bp.head.objective})")
    elif bp.head.head_type == "lm_head":
        hp = last_h * bp.head.vocab_size
        trace.append(f"Head LMHead -> [B, S, {bp.head.vocab_size}] ({bp.head.objective})")
    else:
        hp = last_h * bp.head.out_channels * 9 + bp.head.out_channels
        trace.append(f"Head ConvOut2D -> [B, {bp.head.out_channels}, {bp.stem.sample_height}, {bp.stem.sample_width}] ({bp.head.objective})")
    total += hp
    active += hp
    if bp.head.frozen:
        frozen_total += hp

    trainable_total = max(0, total - frozen_total)
    # bf16 weights (2B) + fp32 AdamW master/m/v (12B) + grad (2B) on trainable params + 2B weights on frozen params
    est_vram_train_gb = round((trainable_total * 16.0 + frozen_total * 2.0) / (1024 ** 3) + 0.8, 2)
    est_vram_infer_gb = round((total * 2.0) / (1024 ** 3) + 0.3, 2)

    return {
        "name": bp.name,
        "modality": bp.modality,
        "source_preset": bp.source_preset,
        "total_layers": bp.total_layers(),
        "total_params": int(total),
        "total_params_m": round(total / 1e6, 2),
        "trainable_params": int(trainable_total),
        "trainable_params_m": round(trainable_total / 1e6, 2),
        "frozen_params": int(frozen_total),
        "frozen_params_m": round(frozen_total / 1e6, 2),
        "active_params": int(active),
        "active_params_m": round(active / 1e6, 2),
        "est_vram_train_gb": est_vram_train_gb,
        "est_vram_infer_gb": est_vram_infer_gb,
        "shape_trace": trace,
    }
