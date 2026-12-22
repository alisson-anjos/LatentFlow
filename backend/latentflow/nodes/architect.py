"""Model Architect nodes: build, clone, mutate, compile, train from scratch, and export pure-PyTorch models."""

from __future__ import annotations

from latentflow.architect.presets import CLONE_PRESET_NAMES, SCALE_PRESETS
from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType

_ACCENT = "#ec4899"


def _arch_port(identifier: str, label: str, required: bool = True) -> PortSpec:
    return PortSpec(id=identifier, label=label, port_type=PortType.ARCHITECTURE, required=required)


@register_node
class ArchCloneNode(BaseNode):
    spec = NodeSpec(
        type="arch_clone",
        title="Clone Existing Architecture",
        category="Model Architect",
        icon="copy",
        accent=_ACCENT,
        description="Clone a real modern model architecture (FLUX, Z-Image, MiniMax-H3, Wan 2.2, Qwen4 MoE, Qwen3, SDXL, VAE) "
                    "or infer one from any local .safetensors file, optionally scaled down (nano/micro/small/medium/full) "
                    "so you can mutate its blocks and train from scratch on a single GPU.",
        outputs=[_arch_port("arch", "Architecture")],
        params=[
            ParamSpec(
                name="source_mode",
                label="Clone Source",
                kind="select",
                default="built_in_preset",
                options=["built_in_preset", "safetensors_file"],
                description="Clone a built-in architecture template or inspect any .safetensors checkpoint header (zero VRAM).",
            ),
            ParamSpec(
                name="preset",
                label="Architecture Preset",
                kind="select",
                default=CLONE_PRESET_NAMES[0],
                options=list(CLONE_PRESET_NAMES),
                visible_when={"source_mode": ["built_in_preset"]},
            ),
            ParamSpec(
                name="safetensors_path",
                label="Checkpoint (.safetensors)",
                kind="string",
                default="",
                placeholder="./workspace/models/model.safetensors",
                visible_when={"source_mode": ["safetensors_file"]},
            ),
            ParamSpec(
                name="scale",
                label="Scale Preset",
                kind="select",
                default="micro (~25M)",
                options=list(SCALE_PRESETS.keys()),
                description="Scale width & depth down for single-GPU from-scratch experiments, or keep 'full'.",
            ),
            ParamSpec(name="name", label="Custom Model Name", kind="string", default="", placeholder="Optional override name"),
        ],
    )


@register_node
class ArchInputStemNode(BaseNode):
    spec = NodeSpec(
        type="arch_input_stem",
        title="Architecture Input Stem",
        category="Model Architect",
        icon="box",
        accent=_ACCENT,
        description="Start a brand-new neural architecture from scratch: define modality (Image DiT, Video DiT, LLM, UNet, VAE), "
                    "input stem (PatchEmbed 2D/3D, TokenEmbed, Conv2D), hidden width, and positional encoding (RoPE 1D/2D/3D).",
        outputs=[_arch_port("arch", "Architecture")],
        params=[
            ParamSpec(name="name", label="Model Name", kind="string", default="MyScratchModel"),
            ParamSpec(
                name="modality",
                label="Modality",
                kind="select",
                default="image_dit",
                options=["image_dit", "video_dit", "audio_dit", "omni_av_dit", "llm", "unet", "vae", "world_model"],
                description="world_model: an agent brain trained on episodes (sensors -> latent -> prediction, "
                            "movement and taught heads), JEPA objective with SIGReg.",
            ),
            ParamSpec(
                name="stem_type",
                label="Input Stem",
                kind="select",
                default="patch_embed_2d",
                options=["patch_embed_2d", "patch_embed_3d", "patch_embed_1d", "token_embed", "conv_in_2d", "sensor_embed"],
            ),
            ParamSpec(name="hidden_size", label="Hidden Size", kind="integer", default=512, min=64, max=8192, step=64),
            ParamSpec(name="in_channels", label="Input Channels", kind="integer", default=16, min=1, max=256),
            ParamSpec(
                name="guide_channels",
                label="Guide / Ref Channels (Head Swap / Edit)",
                kind="integer",
                default=0,
                min=0,
                max=256,
                description="Extra clean conditioning channels concatenated at input (e.g. 16 for Head Swap / Image Edit).",
            ),
            ParamSpec(name="patch_size", label="Spatial Patch Size", kind="integer", default=2, min=1, max=16),
            ParamSpec(name="temporal_patch_size", label="Temporal Patch Size", kind="integer", default=1, min=1, max=8),
            ParamSpec(
                name="audio_channels",
                label="Audio Channels (Omni AV / Audio)",
                kind="integer",
                default=16,
                min=1,
                max=256,
                visible_when={"modality": ["audio_dit", "omni_av_dit"]},
            ),
            ParamSpec(
                name="audio_patch_size",
                label="Audio Patch Size",
                kind="integer",
                default=2,
                min=1,
                max=16,
                visible_when={"modality": ["audio_dit", "omni_av_dit"]},
            ),
            ParamSpec(
                name="sample_audio_len",
                label="Audio Latent Length",
                kind="integer",
                default=64,
                min=8,
                max=1024,
                visible_when={"modality": ["audio_dit", "omni_av_dit"]},
            ),
            ParamSpec(name="vocab_size", label="Vocab Size (LLM)", kind="integer", default=32768, min=256, max=262144),
            ParamSpec(name="cond_dim", label="Conditioning Dim (0=uncond)", kind="integer", default=512, min=0, max=8192, step=64),
            ParamSpec(
                name="pos_encoding",
                label="Positional Encoding",
                kind="select",
                default="rope_2d",
                options=["rope_2d", "rope_3d", "rope_1d", "sinusoidal", "learned", "none"],
            ),
            ParamSpec(name="sample_height", label="Latent Height", kind="integer", default=32, min=8, max=256, step=8),
            ParamSpec(name="sample_width", label="Latent Width", kind="integer", default=32, min=8, max=256, step=8),
            ParamSpec(name="sample_frames", label="Latent Frames (Video)", kind="integer", default=1, min=1, max=64),
            ParamSpec(
                name="sensors",
                label="Sensors (name:values, …)",
                kind="string",
                default="obs:64",
                placeholder="lum:4107, senses:6",
                description="Named sensor vectors per step, as the Episode Dataset names them (it shows the exact line to paste).",
                visible_when={"modality": ["world_model"]},
            ),
            ParamSpec(name="sensor_patch", label="Sensor Patch (values per token)", kind="integer", default=128, min=1, max=4096,
                      description="Long sensors are cut into tokens of this many values; short ones become one token.",
                      visible_when={"modality": ["world_model"]}),
            ParamSpec(name="action_dim", label="Action Size", kind="integer", default=2, min=0, max=256,
                      description="Values per action (0 = a model of observations only, no policy).",
                      visible_when={"modality": ["world_model"]}),
            ParamSpec(name="context_len", label="Context (steps)", kind="integer", default=32, min=2, max=2048,
                      description="How many past steps the causal predictor sees.", visible_when={"modality": ["world_model"]}),
            ParamSpec(name="latent_dim", label="Latent Size", kind="integer", default=192, min=8, max=4096,
                      description="Size of the latent z per step (LeWM uses 192).", visible_when={"modality": ["world_model"]}),
            ParamSpec(name="plastic_memory", label="Plastic Memory (learns while acting)", kind="boolean", default=False,
                      description="Mushroom-body-like fast weights changed during an episode by a learned three-factor rule "
                                  "(learned dopamine); backprop learns how to learn.",
                      visible_when={"modality": ["world_model"]}),
            ParamSpec(name="memory_units", label="Memory Units (Kenyon cells)", kind="integer", default=2048, min=64, max=65536,
                      visible_when={"modality": ["world_model"]}),
            ParamSpec(name="reflex_path", label="Reflex Shortcut", kind="boolean", default=True,
                      description="A gated shortcut from the current latent straight to movement (like a giant fibre escape pathway).",
                      visible_when={"modality": ["world_model"]}),
            ParamSpec(name="frozen", label="Freeze Weights (Model Surgery)", kind="boolean", default=False),
        ],
    )


@register_node
class ArchBlockStackNode(BaseNode):
    spec = NodeSpec(
        type="arch_block_stack",
        title="Architecture Block Stack",
        category="Model Architect",
        icon="layers",
        accent=_ACCENT,
        description="Append or replace a repeatable stack of N modular blocks (DiT, MMDiT Dual-Stream, Causal Decoder, "
                    "Hybrid Linear+Full Attn, or UNet ResBlock) with swappable Attention (MHA/GQA/Linear/CrossAttn), "
                    "FFN (SwiGLU/GeGLU/MLP/Sparse MoE), Norm (RMSNorm/LayerNorm + QK-Norm), and AdaLN-Zero modulation.",
        inputs=[_arch_port("arch", "Architecture")],
        outputs=[_arch_port("arch", "Architecture")],
        params=[
            ParamSpec(
                name="stack_mode",
                label="Stack Mode",
                kind="select",
                default="append",
                options=["append", "replace_all"],
                description="Append a new stage (e.g. Dual-Stream -> Single-Stream) or replace cloned stacks.",
            ),
            ParamSpec(name="stack_name", label="Stage Name", kind="string", default="main_blocks"),
            ParamSpec(
                name="block_type",
                label="Block Type",
                kind="select",
                default="dit_block",
                options=["dit_block", "mmdit_block", "decoder_block", "hybrid_block", "unet_resblock"],
            ),
            ParamSpec(name="num_layers", label="Num Layers (Repeat N×)", kind="integer", default=8, min=1, max=128),
            ParamSpec(name="hidden_size", label="Hidden Size (0=inherit)", kind="integer", default=0, min=0, max=8192, step=64),
            ParamSpec(name="num_heads", label="Attention Heads", kind="integer", default=8, min=1, max=128),
            ParamSpec(name="num_kv_heads", label="KV Heads (GQA)", kind="integer", default=8, min=1, max=128),
            ParamSpec(
                name="attention_type",
                label="Attention",
                kind="select",
                default="mha",
                options=["mha", "gqa", "linear_attn", "cross_attn", "none"],
            ),
            ParamSpec(
                name="ffn_type",
                label="FFN / MoE",
                kind="select",
                default="swiglu",
                options=["swiglu", "geglu", "mlp", "moe"],
            ),
            ParamSpec(name="mlp_ratio", label="MLP Ratio", kind="number", default=4.0, min=1.0, max=8.0, step=0.25),
            ParamSpec(
                name="num_experts",
                label="MoE Experts",
                kind="integer",
                default=8,
                min=2,
                max=128,
                visible_when={"ffn_type": ["moe"]},
            ),
            ParamSpec(
                name="top_k",
                label="MoE Top-K",
                kind="integer",
                default=2,
                min=1,
                max=8,
                visible_when={"ffn_type": ["moe"]},
            ),
            ParamSpec(
                name="shared_expert",
                label="MoE Shared Expert",
                kind="boolean",
                default=True,
                visible_when={"ffn_type": ["moe"]},
            ),
            ParamSpec(name="norm_type", label="Norm", kind="select", default="rmsnorm", options=["rmsnorm", "layernorm"]),
            ParamSpec(name="qk_norm", label="QK-Norm", kind="boolean", default=True),
            ParamSpec(
                name="modulation",
                label="Modulation",
                kind="select",
                default="adaln_zero",
                options=["adaln_zero", "cross_attn", "none"],
            ),
            ParamSpec(
                name="hybrid_full_every",
                label="Full-Attn Every N Layers",
                kind="integer",
                default=4,
                min=1,
                max=16,
                visible_when={"block_type": ["hybrid_block"]},
            ),
            ParamSpec(name="frozen", label="Freeze Weights (Model Surgery)", kind="boolean", default=False),
            ParamSpec(name="zero_init_residual", label="Zero-Init Output (ControlNet / Adapter)", kind="boolean", default=False),
        ],
    )


@register_node
class ArchOutputHeadNode(BaseNode):
    spec = NodeSpec(
        type="arch_output_head",
        title="Architecture Output Head",
        category="Model Architect",
        icon="target",
        accent=_ACCENT,
        description="Attach the output projection head (Unpatchify 2D/3D, LM Head, Conv2D Out) and training objective "
                    "(Flow Matching, V-Prediction, Epsilon, Next-Token CE, Reconstruction L1+MSE).",
        inputs=[_arch_port("arch", "Architecture")],
        outputs=[_arch_port("arch", "Architecture")],
        params=[
            ParamSpec(
                name="head_type",
                label="Output Head",
                kind="select",
                default="unpatchify_2d",
                options=["unpatchify_2d", "unpatchify_3d", "unpatchify_1d", "lm_head", "conv_out_2d", "latent_predictor"],
            ),
            ParamSpec(name="out_channels", label="Output Channels", kind="integer", default=16, min=1, max=256),
            ParamSpec(name="audio_channels", label="Audio Channels (Omni AV)", kind="integer", default=16, min=1, max=256),
            ParamSpec(name="patch_size", label="Spatial Patch Size", kind="integer", default=2, min=1, max=16),
            ParamSpec(name="temporal_patch_size", label="Temporal Patch Size", kind="integer", default=1, min=1, max=8),
            ParamSpec(name="audio_patch_size", label="Audio Patch Size", kind="integer", default=2, min=1, max=16),
            ParamSpec(name="vocab_size", label="Vocab Size (LM Head)", kind="integer", default=32768, min=256, max=262144),
            ParamSpec(
                name="objective",
                label="Training Objective",
                kind="select",
                default="flow_matching",
                options=["flow_matching", "v_prediction", "epsilon", "next_token_ce", "reconstruction_l1_mse", "jepa_sigreg"],
            ),
            ParamSpec(name="pred_horizon", label="Prediction Horizon (steps)", kind="integer", default=1, min=1, max=64,
                      description="Predict the latent 1..N steps ahead from each belief: anticipation.",
                      visible_when={"head_type": ["latent_predictor"]}),
            ParamSpec(name="policy_head", label="Policy Head (movement)", kind="boolean", default=True,
                      visible_when={"head_type": ["latent_predictor"]}),
            ParamSpec(name="extra_heads", label="Extra Taught Heads (name:values, …)", kind="string", default="",
                      placeholder="probe:9, caught:1",
                      description="More targets to teach from the dataset, one head each, read from the belief.",
                      visible_when={"head_type": ["latent_predictor"]}),
            ParamSpec(name="frozen", label="Freeze Weights (Model Surgery)", kind="boolean", default=False),
        ],
    )


@register_node
class ArchCompileNode(BaseNode):
    spec = NodeSpec(
        type="arch_compile",
        title="Compile & Inspect Model",
        category="Model Architect",
        icon="cpu",
        accent=_ACCENT,
        description="Compile an Architecture Blueprint into a real pure-PyTorch nn.Module, inspect exact parameter count, "
                    "shape trace, and VRAM estimate, and optionally warm-start matching tensors from an existing .safetensors file.",
        inputs=[_arch_port("arch", "Architecture")],
        outputs=[
            PortSpec(id="model", label="Compiled Model", port_type=PortType.MODEL),
            _arch_port("arch", "Architecture"),
        ],
        params=[
            ParamSpec(
                name="warm_start_path",
                label="Optional Warm-Start (.safetensors)",
                kind="string",
                default="",
                placeholder="Leave empty for random init from scratch",
            ),
        ],
    )


@register_node
class ArchTrainScratchNode(BaseNode):
    training_steps_param = "steps"
    spec = NodeSpec(
        type="arch_train_scratch",
        title="Train Model From Scratch",
        category="Model Architect",
        icon="flame",
        accent=_ACCENT,
        description="Train any compiled Model Architect network 100% from scratch in pure PyTorch (AdamW + Cosine LR + AMP + "
                    "Gradient Checkpointing) using a connected Dataset or synthetic sanity batches, and export "
                    "model.safetensors + config.json + standalone model.py.",
        inputs=[
            PortSpec(id="model", label="Compiled Model", port_type=PortType.MODEL),
            PortSpec(id="dataset", label="Dataset (Optional)", port_type=PortType.DATASET, required=False),
            PortSpec(id="latent", label="Encoded Latents (Optional)", port_type=PortType.LATENT, required=False),
            PortSpec(id="conditioning", label="Text Conditioning (Optional)", port_type=PortType.CONDITIONING, required=False),
            PortSpec(id="guide", label="Guide / Ref (Optional)", port_type=PortType.TENSOR, required=False),
        ],
        outputs=[
            PortSpec(id="model", label="Trained Model", port_type=PortType.MODEL),
            PortSpec(id="file", label="Saved Checkpoint", port_type=PortType.MODEL_FILE),
        ],
        params=[
            ParamSpec(name="steps", label="Training Steps", kind="integer", default=50, min=1, max=500000),
            ParamSpec(name="batch_size", label="Batch Size", kind="integer", default=2, min=1, max=128),
            ParamSpec(
                name="optimizer_type",
                label="Optimizer",
                kind="select",
                default="AdamW",
                options=["AdamW", "AdamW8bit", "Muon", "CAME", "Lion8bit", "Adafactor", "Prodigy", "Automagic2", "Automagic3", "Automagic4"],
                description="Choose AdamW, Muon (Newton-Schulz, faster from-scratch convergence), CAME (~50% less VRAM), Lion8bit, Adafactor, Prodigy, or Automagic.",
            ),
            ParamSpec(name="lr", label="Learning Rate", kind="number", default=0.0003, min=1e-6, max=0.1, step=0.0001),
            ParamSpec(name="weight_decay", label="Weight Decay", kind="number", default=0.01, min=0.0, max=0.5, step=0.005),
            ParamSpec(
                name="distributed_strategy",
                label="Multi-GPU Strategy",
                kind="select",
                default="single",
                options=["single", "block_parallel", "data_parallel"],
                description="single: 1 GPU; block_parallel: splits transformer blocks across cuda:0..N-1 to fit larger models; data_parallel: parallelizes batches across GPUs.",
            ),
            ParamSpec(name="num_gpus", label="Num GPUs", kind="integer", default=1, min=1, max=8),
            ParamSpec(name="precision", label="Precision", kind="select", default="bf16", options=["bf16", "fp16", "fp32"]),
            ParamSpec(name="grad_checkpointing", label="Gradient Checkpointing", kind="boolean", default=True),
            ParamSpec(name="ema_decay", label="EMA Decay (0=off)", kind="number", default=0.995, min=0.0, max=0.9999, step=0.001),
            ParamSpec(name="cond_dropout", label="CFG Cond Dropout", kind="number", default=0.1, min=0.0, max=0.5, step=0.05),
            ParamSpec(name="cfg_scale", label="Sample CFG Scale", kind="number", default=3.5, min=1.0, max=12.0, step=0.5),
            ParamSpec(name="log_every", label="Log Loss Every N Steps", kind="integer", default=10, min=1, max=1000),
            ParamSpec(name="sample_every", label="Sample Preview Every N Steps (0=off)", kind="integer", default=50, min=0, max=10000),
            ParamSpec(name="sample_steps", label="Euler Sample Steps", kind="integer", default=20, min=2, max=100),
            ParamSpec(name="save_every", label="Save Checkpoint Every N Steps (0=end only)", kind="integer", default=0, min=0, max=50000),
            ParamSpec(name="keep_last_checkpoints", label="Keep Last N Checkpoints (0=keep all)", kind="integer", default=3, min=0, max=100),
            ParamSpec(name="save_optimizer_state", label="Save Optimizer & EMA State (Optional Exact Resume)", kind="boolean", default=False),
            ParamSpec(
                name="resume_from",
                label="Resume From Training State (.pt)",
                kind="string",
                default="",
                placeholder="./workspace/models/.../latest_training_state.pt",
            ),
            ParamSpec(name="wm_seq_len", label="World Model: Window (steps, 0 = context)", kind="integer", default=0, min=0, max=4096,
                      description="World models only: steps per training window."),
            ParamSpec(name="wm_w_prediction", label="World Model: Prediction Weight", kind="number", default=1.0, min=0.0, max=100.0, step=0.1),
            ParamSpec(name="wm_w_sigreg", label="World Model: SIGReg Weight", kind="number", default=0.1, min=0.0, max=10.0, step=0.01,
                      description="Anti-collapse: pushes the latent towards an isotropic Gaussian (LeJEPA / LeWM)."),
            ParamSpec(name="wm_w_policy", label="World Model: Policy Weight", kind="number", default=1.0, min=0.0, max=100.0, step=0.1),
            ParamSpec(name="wm_w_heads", label="World Model: Extra Heads Weight", kind="number", default=1.0, min=0.0, max=100.0, step=0.1),
            ParamSpec(
                name="output_dir",
                label="Output Folder",
                kind="string",
                default="./workspace/models/scratch_model",
                placeholder="./workspace/models/my_scratch_model",
            ),
        ],
    )


@register_node
class ArchSampleNode(BaseNode):
    spec = NodeSpec(
        type="arch_sample",
        title="Sample From Scratch Model",
        category="Model Architect",
        icon="sparkles",
        accent=_ACCENT,
        description="Run pure-PyTorch Euler ODE sampling (or autoregressive decoding for LLMs) on any compiled or trained "
                    "Model Architect model and render live previews (image, video frame strip, audio spectrogram, or Omni AV) into the Gallery.",
        inputs=[
            PortSpec(id="model", label="Model", port_type=PortType.MODEL),
            PortSpec(id="conditioning", label="Conditioning (Optional)", port_type=PortType.CONDITIONING, required=False),
            PortSpec(id="guide", label="Guide / Ref (Optional)", port_type=PortType.TENSOR, required=False),
        ],
        outputs=[
            PortSpec(id="latent", label="Sampled Latent", port_type=PortType.LATENT),
            PortSpec(id="prediction", label="Sampled Output", port_type=PortType.PREDICTION),
        ],
        params=[
            ParamSpec(name="steps", label="Sampling Steps", kind="integer", default=25, min=2, max=100),
            ParamSpec(name="cfg_scale", label="CFG Scale", kind="number", default=3.5, min=1.0, max=12.0, step=0.5),
            ParamSpec(name="seed", label="Seed", kind="integer", default=42, min=0, max=2147483647),
            ParamSpec(
                name="output_size_mode",
                label="Output Size Mode",
                kind="select",
                default="match_ref_1",
                options=["match_ref_1", "match_ref_2", "model_default", "custom"],
            ),
            ParamSpec(name="sample_width", label="Custom Width (px)", kind="integer", default=1024, min=256, max=2048, step=64),
            ParamSpec(name="sample_height", label="Custom Height (px)", kind="integer", default=1024, min=256, max=2048, step=64),
            ParamSpec(
                name="test_prompts",
                label="Validation Prompts (1 per line)",
                kind="code",
                default="",
                placeholder="Optional prompt per validation sample...",
            ),
            ParamSpec(
                name="control_input_paths",
                label="Guide / Reference Images (1 line per sample, separate multiple refs with |)",
                kind="code",
                default="",
                placeholder="/path/to/guide.png | /path/to/reference_body.png",
            ),
            ParamSpec(name="output_path", label="Save Preview PNG", kind="string", default="./workspace/samples/architect_sample.png"),
        ],
    )


@register_node
class ArchExportNode(BaseNode):
    spec = NodeSpec(
        type="arch_export",
        title="Export Standalone Model",
        category="Model Architect",
        icon="download",
        accent=_ACCENT,
        description="Export a compiled or trained Model Architect model to a standalone folder containing "
                    "model.safetensors, config.json, and a clean pure-PyTorch model.py loader.",
        inputs=[PortSpec(id="model", label="Compiled Model", port_type=PortType.MODEL)],
        outputs=[PortSpec(id="file", label="Saved Weights", port_type=PortType.MODEL_FILE)],
        params=[
            ParamSpec(name="output_dir", label="Export Folder", kind="string", default="./workspace/models/exported_arch"),
            ParamSpec(name="dtype", label="Save Dtype", kind="select", default="bf16", options=["bf16", "fp16", "fp32"]),
        ],
    )
