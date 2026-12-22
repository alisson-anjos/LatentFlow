"""Build the same architecture for static inspection and execution."""

from .blueprint import ArchitectureBlueprint, BlockStackSpec, InputStemSpec, OutputHeadSpec


def build_stem(p: dict) -> ArchitectureBlueprint:
    modality = str(p.get("modality") or "image_dit")
    stem = InputStemSpec(
        stem_type=str(p.get("stem_type") or "patch_embed_2d"),
        in_channels=int(p.get("in_channels") or 16),
        guide_channels=int(p.get("guide_channels") or 0),
        patch_size=int(p.get("patch_size") or 2),
        temporal_patch_size=int(p.get("temporal_patch_size") or 1),
        audio_channels=int(p.get("audio_channels") or 16),
        audio_patch_size=int(p.get("audio_patch_size") or 2),
        sample_audio_len=int(p.get("sample_audio_len") or 64),
        vocab_size=int(p.get("vocab_size") or 32768),
        hidden_size=int(p.get("hidden_size") or 512),
        cond_dim=int(p.get("cond_dim") or 0),
        pos_encoding=str(p.get("pos_encoding") or "rope_2d"),
        sample_height=int(p.get("sample_height") or 32),
        sample_width=int(p.get("sample_width") or 32),
        sample_frames=int(p.get("sample_frames") or 1),
        sensors=str(p.get("sensors") or "obs:64"),
        sensor_patch=int(p.get("sensor_patch") or 128),
        action_dim=int(p.get("action_dim") if p.get("action_dim") is not None else 2),
        context_len=int(p.get("context_len") or 32),
        latent_dim=int(p.get("latent_dim") or 192),
        plastic_memory=bool(p.get("plastic_memory", False)),
        memory_units=int(p.get("memory_units") or 2048),
        reflex_path=bool(p.get("reflex_path", True)),
        frozen=bool(p.get("frozen", False)),
    )
    if modality == "world_model" and stem.stem_type != "sensor_embed":
        stem.stem_type = "sensor_embed"
    default_head = {
        "image_dit": OutputHeadSpec(head_type="unpatchify_2d", out_channels=stem.in_channels, patch_size=stem.patch_size, objective="flow_matching"),
        "video_dit": OutputHeadSpec(head_type="unpatchify_3d", out_channels=stem.in_channels, patch_size=stem.patch_size, temporal_patch_size=stem.temporal_patch_size, objective="flow_matching"),
        "omni_av_dit": OutputHeadSpec(head_type="unpatchify_3d", out_channels=stem.in_channels, audio_channels=stem.audio_channels, patch_size=stem.patch_size, temporal_patch_size=stem.temporal_patch_size, audio_patch_size=stem.audio_patch_size, objective="flow_matching"),
        "audio_dit": OutputHeadSpec(head_type="unpatchify_1d", out_channels=stem.in_channels, audio_patch_size=stem.audio_patch_size, objective="flow_matching"),
        "llm": OutputHeadSpec(head_type="lm_head", vocab_size=stem.vocab_size, objective="next_token_ce"),
        "unet": OutputHeadSpec(head_type="conv_out_2d", out_channels=stem.in_channels, objective="epsilon"),
        "vae": OutputHeadSpec(head_type="conv_out_2d", out_channels=stem.in_channels, objective="reconstruction_l1_mse"),
        "world_model": OutputHeadSpec(head_type="latent_predictor", objective="jepa_sigreg"),
    }.get(modality, OutputHeadSpec())

    bp = ArchitectureBlueprint(
        name=str(p.get("name") or "MyScratchModel"),
        source_preset="from_scratch",
        modality=modality,
        stem=stem,
        stacks=[],
        head=default_head,
    )
    return bp


def apply_stack(bp: ArchitectureBlueprint, p: dict) -> BlockStackSpec:
    inherited_h = bp.stacks[-1].hidden_size if bp.stacks else bp.stem.hidden_size
    hidden = int(p.get("hidden_size") or 0) or inherited_h

    stack = BlockStackSpec(
        name=str(p.get("stack_name") or "main_blocks"),
        block_type=str(p.get("block_type") or "dit_block"),
        num_layers=int(p.get("num_layers") or 8),
        hidden_size=hidden,
        num_heads=int(p.get("num_heads") or 8),
        num_kv_heads=int(p.get("num_kv_heads") or 8),
        attention_type=str(p.get("attention_type") or "mha"),
        ffn_type=str(p.get("ffn_type") or "swiglu"),
        mlp_ratio=float(p.get("mlp_ratio") or 4.0),
        num_experts=int(p.get("num_experts") or 8),
        top_k=int(p.get("top_k") or 2),
        shared_expert=bool(p.get("shared_expert", True)),
        norm_type=str(p.get("norm_type") or "rmsnorm"),
        qk_norm=bool(p.get("qk_norm", True)),
        modulation=str(p.get("modulation") or "adaln_zero"),
        hybrid_full_every=int(p.get("hybrid_full_every") or 4),
        frozen=bool(p.get("frozen", False)),
        zero_init_residual=bool(p.get("zero_init_residual", False)),
    )
    if str(p.get("stack_mode") or "append") == "replace_all":
        bp.stacks = [stack]
    else:
        bp.stacks.append(stack)
    return stack


def apply_head(bp: ArchitectureBlueprint, p: dict) -> None:
    bp.head = OutputHeadSpec(
        head_type=str(p.get("head_type") or bp.head.head_type),
        out_channels=int(p.get("out_channels") or bp.head.out_channels),
        audio_channels=int(p.get("audio_channels") or bp.head.audio_channels),
        patch_size=int(p.get("patch_size") or bp.head.patch_size),
        temporal_patch_size=int(p.get("temporal_patch_size") or bp.head.temporal_patch_size),
        audio_patch_size=int(p.get("audio_patch_size") or bp.head.audio_patch_size),
        vocab_size=int(p.get("vocab_size") or bp.head.vocab_size),
        objective=str(p.get("objective") or bp.head.objective),
        pred_horizon=int(p.get("pred_horizon") or bp.head.pred_horizon),
        policy_head=bool(p.get("policy_head", bp.head.policy_head)),
        extra_heads=str(p.get("extra_heads") if p.get("extra_heads") is not None else bp.head.extra_heads),
        frozen=bool(p.get("frozen", False)),
    )
    if bp.modality == "world_model" and (bp.head.head_type != "latent_predictor" or bp.head.objective != "jepa_sigreg"):
        raise RuntimeError("Architecture Output Head: a world model needs the 'latent_predictor' head and the 'jepa_sigreg' objective.")
