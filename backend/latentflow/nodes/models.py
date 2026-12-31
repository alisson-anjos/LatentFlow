from latentflow.core.registry import BaseNode, register_node
from latentflow.core.arch_specs import DIT_SPECS
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType
from latentflow.models.common.adapters import KINDS


@register_node
class LoRAAdapterNode(BaseNode):
    spec = NodeSpec(
        type="lora_adapter",
        title="LoRA / Adapter",
        category="Models",
        icon="sliders",
        accent="#facc15",
        description="Adds trainable adapters to DiT or Unified MoE blocks: LoRA, DoRA and the LyCORIS algorithms (LoHa, LoKr, GLoRA, OFT, IA3, BOFT, full difference).",
        inputs=[],
        outputs=[
            PortSpec(id="lora", label="LoRA Config", port_type=PortType.LORA),
        ],
        params=[
            ParamSpec(
                name="adapter_type",
                label="Adapter Type",
                kind="select",
                default="LoRA",
                options=[*KINDS, "Full Fine-Tune"],
                description="LoRA / DoRA, or a LyCORIS algorithm: LoHa (product of two low rank pairs), LoKr (Kronecker product, very small files), "
                            "GLoRA, OFT (trained rotations), IA3 (a gain per input channel), BOFT (orthogonal, butterfly structured), "
                            "Full (diff) (every targeted weight; large). All save in layouts ComfyUI loads, except IA3 and BOFT, "
                            "which save in the Studio's own layout for now.",
            ),
            ParamSpec(
                name="init_from_lora_path",
                label="Continue From LoRA (optional)",
                kind="string",
                default="",
                placeholder="./workspace/runs/.../previous_lora.safetensors or @latest:my_high_pass",
                visible_when={"adapter_type": list(KINDS)},
                description="To keep training a LoRA you already have, choose its .safetensors file here. Leave it empty to start a new one. @latest:<Output Filename> uses the final LoRA of the newest completed training with that name, looked up when this training starts, so queued passes can chain.",
            ),
            ParamSpec(
                name="rank",
                label="Rank (dim)",
                kind="integer",
                default=32,
                min=4,
                max=256,
                visible_when={"adapter_type": ["LoRA", "DoRA", "LoHa", "LoKr", "GLoRA", "BOFT"]},
                description="Low-rank dimension. In LoKr it only acts when smaller than half the large factor; otherwise that factor is kept full. In BOFT it is the size of the low rank pair under the orthogonal change. IA3 has no rank.",
            ),
            ParamSpec(
                name="alpha",
                label="Alpha",
                kind="integer",
                default=32,
                min=1,
                max=256,
                visible_when={"adapter_type": ["LoRA", "DoRA", "LoHa", "LoKr", "GLoRA", "BOFT"]},
                description="Adapter scaling factor (alpha / rank). In LoKr with full factors it has no effect. IA3 has no alpha.",
            ),
            ParamSpec(
                name="factor",
                label="Factor / Block Size",
                kind="integer",
                default=-1,
                min=-1,
                max=128,
                visible_when={"adapter_type": ["LoKr", "OFT", "BOFT"]},
                description="LoKr: size of the small Kronecker factor, which decides the file size (-1: as square as possible). "
                            "OFT: size of each rotated block (-1: 16). "
                            "BOFT: side of the butterfly block, which has to be a power of two that divides the layer's output "
                            "(-1: the largest one that does).",
            ),
            ParamSpec(
                name="decompose_both",
                label="Decompose Both Factors",
                kind="boolean",
                default=False,
                visible_when={"adapter_type": ["LoKr"]},
                description="Also keep the small LoKr factor as a low rank pair (when rank is small enough).",
            ),
            ParamSpec(
                name="weight_decompose",
                label="Weight Decomposition (DoRA)",
                kind="boolean",
                default=False,
                visible_when={"adapter_type": ["LoHa", "LoKr"]},
                description="Train the weight lengths apart from their direction, as DoRA does (DoHa, DoKr).",
            ),
            ParamSpec(
                name="target_modules",
                label="Target Modules (auto if blank)",
                kind="string",
                default="to_q,to_k,to_v,to_out.0,ffn.w1,ffn.w2,ffn.w3",
                visible_when={"adapter_type": list(KINDS)},
                description="Comma-separated linear layers for adapter injection.",
            ),
            ParamSpec(
                name="target_blocks",
                label="Target Blocks (optional)",
                kind="string",
                default="",
                placeholder="e.g. single_blocks:1-16 or double_blocks:0-7,single_blocks:0-1 or 0-20",
                visible_when={"adapter_type": list(KINDS)},
                description="Optional block range filter for surgical Identity / Style / Detail LoRAs. Leave blank to train all blocks.",
            ),
            ParamSpec(
                name="distillation_adapter_path",
                label="Distillation / Assistant Adapter",
                kind="string",
                default="",
                placeholder="empty = the model's default; none = off; file or user/repo/file.safetensors",
                visible_when={"adapter_type": ["LoRA", "LoHa", "LoKr", "GLoRA", "Full (diff)"]},
                description="Optional (De-distillation / Context LoRA): a frozen adapter active while training, off in samples and not exported. Use de-distillation adapters (ostris/minimax_h3_training_adapter, ostris/ideogram_4_training_adapter, ShootTheSound/Fizgig-MiniMax-H3-Image-Training-Adapter, ShootTheSound/Fizgig-Qwen-Image-2.1-Training-Adapter) or any frozen Context LoRA (character/style) on MOSS-Image, FLUX.2 Klein, Qwen-Image-2.1, MiniMax-H3, Ideogram-4.6, or LTX-2.5. Set to 'none' to disable.",
            ),
            ParamSpec(
                name="distillation_adapter_weight",
                label="Distillation Adapter Weight",
                kind="number",
                default=1.0,
                min=-2.0,
                max=2.0,
                step=0.05,
                visible_when={"adapter_type": ["LoRA", "LoHa", "LoKr", "GLoRA", "Full (diff)"]},
                description="Scaling strength of the frozen Distillation / Assistant adapter (1.0 default; negative values can de-distill).",
            ),
            ParamSpec(
                name="ema_decay",
                label="EMA Decay (Full FT)",
                kind="number",
                default=0.999,
                min=0.0,
                max=0.99999,
                step=0.0005,
                visible_when={"adapter_type": ["Full Fine-Tune"]},
                description="Exponential Moving Average decay for stabilizing full-weight fine-tuning (0 disables EMA).",
            ),
            ParamSpec(
                name="freeze_layers_regex",
                label="Freeze Layers Regex (Optional)",
                kind="string",
                default="",
                placeholder="e.g. patch_embed|time_embed",
                visible_when={"adapter_type": ["Full Fine-Tune"]},
                description="Optional regex matching layer names to keep frozen during Full Fine-Tune.",
            ),
            ParamSpec(
                name="export_format",
                label="Export Format",
                kind="select",
                default="comfyui",
                options=["comfyui", "diffusers", "ai_toolkit", "musubi"],
                description="Output checkpoint weight naming convention (.safetensors).",
            ),
        ],
    )


@register_node
class DiTModelNode(BaseNode):
    spec = NodeSpec(
        type="dit_model",
        title="Generative Backbone",
        category="Models",
        icon="cpu",
        accent="#fb923c",
        description="The Architecture field selects the model to train. Configure its weights, quantization and block swapping here.",
        inputs=[
            PortSpec(id="latent", label="Noisy Latent", port_type=PortType.LATENT),
            PortSpec(id="guide_latent", label="Guide / Ref Latent", port_type=PortType.LATENT, required=False),
            PortSpec(id="text", label="Direct Prompt (Unified)", port_type=PortType.TEXT_BATCH, required=False),
            PortSpec(id="conditioning", label="Text Cond (External)", port_type=PortType.CONDITIONING, required=False),
            PortSpec(id="lora", label="LoRA Adapter", port_type=PortType.LORA, required=False),
            PortSpec(id="device", label="GPU Target", port_type=PortType.DEVICE, required=False),
            PortSpec(id="patch_plan", label="Patch Plan", port_type=PortType.PATCH_PLAN, required=False),
            PortSpec(id="merged_middle", label="Merged Middle", port_type=PortType.MERGED_MIDDLE, required=False),
        ],
        outputs=[
            PortSpec(id="prediction", label="Model Pred", port_type=PortType.PREDICTION),
            PortSpec(id="model", label="Trainable Model", port_type=PortType.MODEL),
        ],
        params=[
            ParamSpec(
                name="architecture",
                label="Model Adapter",
                kind="select",
                default="MiniMax-H3-Image",
                options=[
                    "MiniMax-H3-Image",
                    "MiniMax-H3-Video-Ref2VA",
                    "MiniMax-H3-Video-FL2VA",
                    "FLUX.2-Klein-9B",
                    "FLUX.2-Klein-4B",
                    "Qwen-Image-2.1",
                    "MOSS-Image",
                    "LTX-2.5",
                    "MAGI-2",
                    "Z-Image-Turbo",
                    "Z-Image",
                    "Ideogram-4",
                    "Ideogram-4.6",
                ],
                option_groups={
                    "MiniMax-H3-Image": DIT_SPECS["MiniMax-H3-Image"]["family"],
                    "MiniMax-H3-Video-Ref2VA": DIT_SPECS["MiniMax-H3-Video-Ref2VA"]["family"],
                    "MiniMax-H3-Video-FL2VA": DIT_SPECS["MiniMax-H3-Video-FL2VA"]["family"],
                    "FLUX.2-Klein-9B": DIT_SPECS["FLUX.2-Klein-9B"]["family"],
                    "FLUX.2-Klein-4B": DIT_SPECS["FLUX.2-Klein-4B"]["family"],
                    "Qwen-Image-2.1": DIT_SPECS["Qwen-Image-2.1"]["family"],
                    "MOSS-Image": DIT_SPECS["MOSS-Image"]["family"],
                    "LTX-2.5": DIT_SPECS["LTX-2.5"]["family"],
                    "MAGI-2": DIT_SPECS["MAGI-2"]["family"],
                    "Z-Image-Turbo": DIT_SPECS["Z-Image-Turbo"]["family"],
                    "Z-Image": DIT_SPECS["Z-Image"]["family"],
                    "Ideogram-4": DIT_SPECS["Ideogram-4"]["family"],
                    "Ideogram-4.6": DIT_SPECS["Ideogram-4.6"]["family"],
                },
                description="Target generative backbone architecture. Controls latent channels, RoPE, control-image packing, and compatibility validation.",
            ),
            ParamSpec(
                name="model_source",
                label="Model Source",
                kind="select",
                default="huggingface_auto",
                options=["huggingface_auto", "local_safetensors_or_folder"],
                description="Auto-download from Hugging Face Hub (uses your HF Token) or load directly from a local folder or .safetensors checkpoint on disk.",
            ),
            ParamSpec(
                name="local_model_path",
                label="Local Folder / .safetensors Path",
                kind="string",
                default="./workspace/models/MiniMax-H3-Image",
                placeholder="./workspace/models/model.safetensors or folder",
                visible_when={"model_source": ["local_safetensors_or_folder"]},
                description="Absolute or relative path to a local diffusers folder or single .safetensors checkpoint on disk.",
            ),
            ParamSpec(
                name="magi2_version",
                label="MAGI-2 Version",
                kind="select",
                default="w4a8",
                options=[
                    "w4a8",
                    "entropack_perexpert_3.4b",
                    "entropack_perexpert_3b",
                    "entropack_perexpert_2.2b",
                    "entropack_perexpert_1.8b",
                    "entropack_3.4b",
                    "entropack_3b",
                    "entropack_2.3b",
                    "qtip_2bit",
                    "entropack_2b",
                    "entropack_1.7b",
                    "qtip_15_mix",
                ],
                visible_when={"architecture": ["MAGI-2"], "model_source": ["huggingface_auto"]},
                description="Which version of the frozen MAGI-2 the LoRA is trained on. Taken from ./workspace/models/MAGI-2 when it is there, "
                            "downloaded otherwise. The LoRA works on every version.",
            ),
            ParamSpec(
                name="quantization",
                label="Quantization",
                kind="select",
                default="none (bf16)",
                visible_when={"architecture": ["MiniMax-H3-Image", "MiniMax-H3-Video-Ref2VA", "MiniMax-H3-Video-FL2VA", "FLUX.2-Klein-9B", "FLUX.2-Klein-4B", "Qwen-Image-2.1", "MOSS-Image", "LTX-2.5",
                                               "Z-Image-Turbo", "Z-Image", "Ideogram-4", "Ideogram-4.6"]},
                options=[
                    "none (bf16)",
                    "int8convrot",
                    "w4a8",
                    "entropack",
                    "fp8_e4m3",
                    "fp8_scaled",
                    "nf4 (QLoRA)",
                    "qint8 (quanto)",
                ],
                description="Weight quantization during training (int8convrot uses rotated INT8 for high-fidelity low-VRAM DiT training; fp8_e4m3 / nf4 save 50-70% VRAM).",
            ),
            ParamSpec(
                name="offload_strategy",
                label="Training Offloading",
                kind="select",
                default="none",
                options=[
                    "none",
                    "block_swap_cpu",
                    "layer_offload_pinned",
                    "cpu_offload_optimizer",
                    "sequential_cpu_offload",
                ],
                description="Offloads transformer blocks or optimizer states to system RAM during training so 30B+ models fit on 24-32GB GPUs.",
            ),
            ParamSpec(
                name="block_swap_layers",
                label="Offloaded Blocks (CPU)",
                kind="integer",
                default=12,
                min=0,
                max=50,
                visible_when={"offload_strategy": ["block_swap_cpu", "layer_offload_pinned"]},
                description="Number of transformer blocks streamed asynchronously between CPU RAM and GPU VRAM each step.",
            ),
            ParamSpec(
                name="offload_aux_models",
                label="Offload VAE & Text Enc",
                kind="boolean",
                default=True,
                description="Moves frozen VAE and Text Encoder to CPU RAM immediately after encoding/caching latents.",
            ),
            ParamSpec(
                name="is_edit_training",
                label="Multi-Control / Edit Mode",
                kind="boolean",
                default=False,
                description="Enables multi-reference image-to-image / video-to-video guide conditioning.",
            ),
            ParamSpec(
                name="num_control_images",
                label="Control / Ref Count (X)",
                kind="integer",
                default=1,
                min=0,
                max=12,
                visible_when={"is_edit_training": [True]},
                description="Number of control/reference images or clips packed per training sample (up to 12 for H3, 10 for Qwen-Image-2.1, 4 for FLUX.2 / MOSS).",
            ),
            ParamSpec(
                name="control_latent_only",
                label="Guide Latents Only (Bypass Text Enc)",
                kind="boolean",
                default=False,
                visible_when={"is_edit_training": [True]},
                description="Routes reference/control media directly as Guide Latents into the DiT, bypassing the VLM/Text Encoder (reduces embed cache and improves IC-LoRA / Ref2VA convergence).",
            ),
            ParamSpec(
                name="guide_rope_layout",
                label="Guide RoPE Layout",
                kind="select",
                default="overlap",
                options=["overlap", "sidecar"],
                visible_when={"is_edit_training": [True]},
                description="How guide/control latents sit in 3D RoPE space: 'overlap' shares target (h,w) grid for pixel-aligned IC-LoRA; 'sidecar' shifts guide to the right of target.",
            ),
            ParamSpec(
                name="reference_source_phase",
                label="Reference Source Phase (v1)",
                kind="boolean",
                default=False,
                visible_when={"is_edit_training": [True]},
                description="Adds channel-indexed rotary source phase (h3_source_phase_v1) so the DiT cleanly distinguishes target tokens (phase=0) from guide/reference channels.",
            ),
            ParamSpec(
                name="reference_phase_scale",
                label="Source Phase Scale",
                kind="number",
                default=1.0,
                min=0.0,
                max=10.0,
                step=0.1,
                visible_when={"reference_source_phase": [True]},
                description="Multiplier for the rotary source phase applied to guide/reference tokens.",
            ),
            ParamSpec(
                name="guide_keep_aspect",
                label="Guide Keep Aspect Ratio",
                kind="boolean",
                default=False,
                visible_when={"is_edit_training": [True]},
                description="Preserves the guide image's own aspect ratio on the /32 patch grid instead of cropping/fitting to the target canvas.",
            ),
            ParamSpec(
                name="h3_local_residual",
                label="H3 Local Residual (experimental)",
                description="Train only a block 44 residual from source tracks. Requires a dedicated checkpoint loader.",
                kind="boolean",
                default=False,
                visible_when={"architecture": ["MiniMax-H3-Video-Ref2VA"]},
            ),
            ParamSpec(
                name="align_video_refs",
                label="Align Video Refs (IC-LoRA RoPE)",
                kind="boolean",
                default=False,
                visible_when={"architecture": ["MiniMax-H3-Video-Ref2VA"]},
                description="Aligns control video guide latents directly onto the target RoPE clock & spatial grid for pixel-aligned V2V training.",
            ),
            ParamSpec(
                name="fl2va_anchor_mode",
                label="FL2VA Anchor Mode",
                kind="select",
                default="first_and_last",
                options=["first_only", "first_and_last", "last_only"],
                visible_when={"architecture": ["MiniMax-H3-Video-FL2VA"]},
                description="Specifies whether first frame, last frame, or both act as hard spatial anchor latents.",
            ),
            ParamSpec(
                name="rgba_alpha_channel",
                label="Train RGBA Alpha Channel",
                kind="boolean",
                default=False,
                visible_when={"architecture": ["Qwen-Image-2.1"]},
                description="Enables native 64ch RGBA transparent background training on Qwen-Image-2.1.",
            ),
            ParamSpec(
                name="ram_cache_gb",
                label="RAM for Weights (GB)",
                kind="number",
                default=0,
                min=0,
                max=1024,
                step=1,
                visible_when={"architecture": ["MAGI-2"]},
                description="MAGI-2 with EntroPack weights only: how much of the model stays in RAM instead of being read from "
                            "the disk at every pass. 0 chooses it from the free RAM.",
            ),
            ParamSpec(
                name="vram_cache_gb",
                label="VRAM for Weights (GB)",
                kind="number",
                default=0,
                min=0,
                max=256,
                step=1,
                visible_when={"architecture": ["MAGI-2"]},
                description="MAGI-2 with EntroPack weights only: keep compressed slabs resident in GPU HBM to avoid PCIe transfers "
                            "(e.g. 145 GB on a B200 holds Per-Expert 2.2b 100% in VRAM). 0 keeps slabs in host RAM.",
            ),
            ParamSpec(
                name="gradient_checkpointing",
                label="Grad Checkpointing",
                kind="boolean",
                default=True,
                description="Recomputes activations on backward pass to drastically reduce VRAM usage.",
            ),
            ParamSpec(
                name="grad_checkpoint_mode",
                label="Grad Checkpoint Mode",
                kind="select",
                default="full",
                options=["full", "auto", "partial_50", "partial_25"],
                visible_when={"gradient_checkpointing": [True]},
                description="'full' saves maximum VRAM; 'partial_50' / 'partial_25' speed up steps on 24–48 GB GPUs; 'auto' disables or reduces checkpointing when GPU VRAM headroom allows.",
            ),
        ],
    )



@register_node
class TensorAdapterNode(BaseNode):
    spec = NodeSpec(
        type="tensor_adapter",
        title="Tensor Adapter / Projection",
        category="Models",
        icon="sliders",
        accent="#f59e0b",
        description="Bridges incompatible model architectures by projecting latent channels (e.g. 16ch -> 24ch), text hidden dims (e.g. 3584d -> 5376d), or spatial scales (8x <-> 16x) using a trainable Conv1x1, MLP connector, Perceiver Resampler, or deterministic pad/slice.",
        inputs=[
            PortSpec(id="latent", label="Input Latent", port_type=PortType.LATENT, required=False),
            PortSpec(id="conditioning", label="Input Conditioning", port_type=PortType.CONDITIONING, required=False),
            PortSpec(id="signal", label="Any Tensor", port_type=PortType.TENSOR, required=False),
        ],
        outputs=[
            PortSpec(id="latent", label="Adapted Latent", port_type=PortType.LATENT),
            PortSpec(id="conditioning", label="Adapted Conditioning", port_type=PortType.CONDITIONING),
            PortSpec(id="signal", label="Adapted Tensor", port_type=PortType.TENSOR),
        ],
        params=[
            ParamSpec(
                name="adapter_kind",
                label="Transform Architecture",
                kind="select",
                default="mlp_connector",
                options=[
                    "conv1x1_proj",
                    "mlp_connector",
                    "perceiver_resampler",
                    "spatial_pixel_unshuffle",
                    "pad_or_slice",
                    "grounding_prompt_tokens",
                ],
                description="Layer used to bridge mismatched tensors: Conv1x1/Linear projection, 2-layer GELU MLP connector (LLaVA/Qwen-VL style), Perceiver Cross-Attn Resampler, PixelUnshuffle spatial adapter, zero-param Pad/Slice, or Grounding Prompt Tokens (a VLM encoder's grounding-heads readout -> prompt tokens and a zero-initialised dense prior for a Segmentation Model).",
            ),
            ParamSpec(
                name="target_channels_or_dim",
                label="Target Channels / Dim",
                kind="integer",
                default=24,
                min=1,
                max=16384,
                description="Output channel count (for LATENT, e.g. 24 for MiniMax-H3, 32 for FLUX.2, 16 for Qwen) or hidden dim (for CONDITIONING, e.g. 5376, 4096, 3584).",
            ),
            ParamSpec(
                name="spatial_scale",
                label="Spatial Scale Factor",
                kind="select",
                default="1.0 (Keep)",
                options=["1.0 (Keep)", "0.5 (Downsample 2x)", "2.0 (Upsample 2x)", "0.25 (Downsample 4x)"],
                description="Adjusts spatial resolution when bridging VAEs with different compression factors (e.g. 8x -> 16x uses 0.5).",
            ),
            ParamSpec(
                name="norm_layer",
                label="Output Normalization",
                kind="select",
                default="rmsnorm",
                options=["rmsnorm", "layernorm", "groupnorm", "none"],
                description="Stabilizes projected tensor magnitudes before entering the downstream backbone.",
            ),
            ParamSpec(
                name="trainable",
                label="Trainable Weights",
                kind="boolean",
                default=True,
                description="When enabled, optimizer updates this adapter's weights jointly with LoRA/DiT during training.",
            ),
            ParamSpec(
                name="init_method",
                label="Weight Initialization",
                kind="select",
                default="xavier_uniform",
                options=["xavier_uniform", "zero_init", "identity_pad"],
                description="Initialization strategy (zero_init or identity_pad preserves pretrained representations at step 0).",
            ),
            ParamSpec(
                name="prompt_tokens",
                label="Prompt Tokens per Instance",
                kind="integer",
                default=4,
                min=1,
                max=32,
                visible_when={"adapter_kind": ["grounding_prompt_tokens"]},
                description="How many prompt tokens each grounded instance becomes (plus one token pooled from the segmenter's own image features with the native mask as weights).",
            ),
            ParamSpec(
                name="adapter_hidden",
                label="Hidden Width",
                kind="integer",
                default=1024,
                min=64,
                max=8192,
                visible_when={"adapter_kind": ["grounding_prompt_tokens"]},
                description="Width of the MLP that projects the VLM's instance states to prompt tokens.",
            ),
            ParamSpec(
                name="init_from",
                label="Initial Weights (.safetensors)",
                kind="string",
                default="",
                placeholder="./workspace/adapters/previous_run.safetensors",
                visible_when={"adapter_kind": ["grounding_prompt_tokens"]},
                description="Optional: continue from a saved adapter instead of a fresh initialisation.",
            ),
        ],
    )


@register_node
class SegmentationModelNode(BaseNode):
    spec = NodeSpec(
        type="segmentation_model",
        title="Segmentation Model",
        category="Models",
        icon="scan",
        accent="#14b8a6",
        description="A frozen promptable segmenter (SAM 3.1 / SAM 3) driven by prompt tokens instead of its own text encoder: its image encoder, prompt-image encoder, DETR decoder, presence head and mask head run unchanged, and gradients flow into the connected prompt adapter.",
        inputs=[
            PortSpec(id="media", label="Images", port_type=PortType.MEDIA_BATCH, required=False),
            PortSpec(id="prompt", label="Prompt Tokens", port_type=PortType.CONDITIONING),
        ],
        outputs=[
            PortSpec(id="prediction", label="Masks & Scores", port_type=PortType.PREDICTION),
            # what the optimizer trains: the prompt adapter feeding this segmenter
            PortSpec(id="model", label="Trainable Model", port_type=PortType.MODEL),
        ],
        params=[
            ParamSpec(
                name="family",
                label="Model Family",
                kind="select",
                default="SAM 3.1",
                options=["SAM 3.1", "SAM 3"],
                description="Which segmenter architecture the checkpoint holds.",
            ),
            ParamSpec(
                name="checkpoint",
                label="Checkpoint (.safetensors)",
                kind="string",
                default="./workspace/models/sam3.1_multiplex_fp16.safetensors",
                placeholder="./workspace/models/sam3.1_multiplex_fp16.safetensors",
                description="Segmenter weights. The detector part is used; tracker weights in the same file are ignored here.",
            ),
            ParamSpec(
                name="library_path",
                label="Model Code Folder (Optional)",
                kind="string",
                default="",
                placeholder="/path/containing/sam3_lib",
                description="Folder that contains the segmenter's PyTorch package (sam3_lib) when it is not installed; also read from SAM3_LIB_PATH.",
            ),
        ],
    )



@register_node
class PatchPlanNode(BaseNode):
    spec = NodeSpec(
        type="patch_plan",
        title="Patch Plan",
        category="Models",
        icon="grid",
        accent="#f59e0b",
        description="Generates the video with fewer, larger tokens (MiniMax-H3 Video): a fine size for every step and an "
                    "optional coarser size at high noise. New projections start from the model's own and train with the "
                    "adapter; pair it with Distill from Base.",
        inputs=[],
        outputs=[PortSpec(id="patch_plan", label="Patch Plan", port_type=PortType.PATCH_PLAN)],
        params=[
            ParamSpec(name="fine_patch", label="Fine Patch", kind="select", default="2x2x2", options=["1x2x2", "2x2x2", "1x4x4"],
                      description="Token size used at every noise level (or below 'Coarse From' when a coarse size is set). "
                                  "It sets the largest video that fits, since the last steps always use it."),
            ParamSpec(name="coarse_patch", label="Coarse Patch", kind="select", default="none",
                      options=["none", "2x2x2", "1x4x4", "2x4x4"],
                      description="Larger tokens for the noisy steps, where the model settles layout and motion; detail comes "
                                  "in the fine steps. Each size trains only on its own noise range."),
            ParamSpec(name="coarse_from", label="Coarse From (noise)", kind="number", default=0.7, min=0.05, max=0.999,
                      step=0.01, visible_when={"coarse_patch": ["2x2x2", "1x4x4", "2x4x4"]},
                      description="Noise level (1 = pure noise) at and above which the coarse size is used."),
            ParamSpec(name="level_embedding", label="Size Embedding", kind="boolean", default=True,
                      description="A learned vector per token size, starting at zero, that tells the blocks which size they see."),
            ParamSpec(name="conditioning_mix", label="Self-Distill Conditioning", kind="select", default="dataset",
                      options=["dataset", "mixed_t2v_fl2va_ref2va"],
                      description="For Ref2VA Patch Plan self-distillation without guide folders: 'mixed_t2v_fl2va_ref2va' "
                                  "deterministically pairs clips as T2V, FL2VA (first frame), and Ref2VA (<Picture 1> from a cropped clip frame)."),
        ],
    )


@register_node
class MergedMiddleNode(BaseNode):
    spec = NodeSpec(
        type="merged_middle",
        title="Merged Middle",
        category="Models",
        icon="layers",
        accent="#e879f9",
        description="Runs the middle blocks of MiniMax-H3 Video on one token per 2 x 2 (1x4x4) and keeps native tokens in the "
                    "first and last blocks. Connect a Spatial Key to train back the detail that merging loses; the model "
                    "itself stays frozen.",
        inputs=[PortSpec(id="spatial_key", label="Spatial Key", port_type=PortType.SPATIAL_KEY, required=False)],
        outputs=[PortSpec(id="merged_middle", label="Merged Middle", port_type=PortType.MERGED_MIDDLE)],
        params=[
            ParamSpec(name="first_blocks", label="Native Blocks at Start", kind="integer", default=4, min=0, max=48,
                      description="Blocks on native tokens before the merge. H3 needs a few of them: without any, the picture breaks."),
            ParamSpec(name="last_blocks", label="Native Blocks at End", kind="integer", default=16, min=0, max=48,
                      description="Blocks on native tokens after the merge. Fewer are faster and leave more detail to the Spatial Key."),
            ParamSpec(name="noise_from", label="Active From (noise)", kind="number", default=0.0, min=0.0, max=0.99, step=0.01,
                      description="Lowest noise level at which the blocks are merged (0: clean video)."),
            ParamSpec(name="noise_to", label="Active To (noise)", kind="number", default=1.0, min=0.01, max=1.0, step=0.01,
                      description="Highest noise level at which the blocks are merged (1: pure noise)."),
            ParamSpec(name="train_lora", label="Train the LoRA Too", kind="boolean", default=False,
                      description="Off: only the Spatial Key learns, so the model and its prompt following do not change. "
                                  "On: the LoRA of the graph trains with it."),
        ],
    )


@register_node
class SpatialKeyNode(BaseNode):
    spec = NodeSpec(
        type="spatial_key",
        title="Spatial Plato's Key",
        category="Models",
        icon="key",
        accent="#fcd34d",
        description="Learns what is lost when 2 x 2 tokens become one, by matching the frozen model on native tokens. A linear key "
                    "is solved first, then small blocks that start at zero learn the rest. It only adds detail inside each "
                    "cell: the average of the cell never changes.",
        inputs=[],
        outputs=[PortSpec(id="spatial_key", label="Spatial Key", port_type=PortType.SPATIAL_KEY)],
        params=[
            ParamSpec(name="rank", label="Key Rank", kind="integer", default=256, min=16, max=2048, step=16,
                      description="Width of the key. Higher holds more detail and makes a larger file."),
            ParamSpec(name="flow_blocks", label="Flow Blocks", kind="integer", default=2, min=1, max=8,
                      description="Small trained blocks that look at neighbours in space and time."),
            ParamSpec(name="start", label="Start", kind="select", default="ridge", options=["ridge", "zero"],
                      description="How the linear part of the key is made. It does not change during training."),
            ParamSpec(name="fit_samples", label="Clips for the Linear Key", kind="integer", default=32, min=1, max=512,
                      description="Noisy clips used to solve the linear key before step 1. Each one runs the model twice. "
                                  "Every fifth one only checks the result."),
            ParamSpec(name="ridge", label="Ridge", kind="number", default=0.03, min=0.0001, max=10.0, step=0.01,
                      visible_when={"start": ["ridge"]},
                      description="Regularisation of the solution. Raise it with few clips."),
            ParamSpec(name="match_weight", label="Inner Match Weight", kind="number", default=1.0, min=0.0, max=100.0, step=0.1,
                      description="Weight of the share of lost detail that is still missing where the merge ends (1: nothing restored, "
                                  "0: perfect). Above 0 the frozen model also runs at every step."),
        ],
    )
