from latentflow.core.arch_specs import TEXT_ENCODER_SPECS, VAE_SPECS
from latentflow.engine.platos_key_engine import TARGET_SOURCES
from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType

_VAE_OPTIONS = list(VAE_SPECS.keys())
_TEXT_ENCODER_OPTIONS = list(TEXT_ENCODER_SPECS.keys())
_VAE_FAMILIES = {name: spec["family"] for name, spec in VAE_SPECS.items()}
_TEXT_ENCODER_FAMILIES = {name: spec["family"] for name, spec in TEXT_ENCODER_SPECS.items()}


@register_node
class TextEncoderNode(BaseNode):
    spec = NodeSpec(
        type="text_encoder",
        title="LLM / VLM / Text Encoder",
        category="Encoders",
        icon="type",
        accent="#a78bfa",
        description="Loads any LLM, VLM, or Text Encoder (Qwen3/3.5, Qwen3-VL, Gemma, Llama, CLIP/T5/UMT5) for prompt conditioning or as Donor/Target in Plato's Key calibration.",
        inputs=[
            PortSpec(id="text", label="Prompt / Text", port_type=PortType.TEXT_BATCH, required=False),
            PortSpec(id="guide", label="Ref / Control Media (VLM)", port_type=PortType.GUIDE_BATCH, required=False),
        ],
        outputs=[
            PortSpec(id="conditioning", label="Conditioning / Hidden", port_type=PortType.CONDITIONING),
        ],
        params=[
            ParamSpec(
                name="encoder_arch",
                label="Encoder Preset",
                kind="select",
                default=_TEXT_ENCODER_OPTIONS[0],
                options=_TEXT_ENCODER_OPTIONS,
                option_groups=_TEXT_ENCODER_FAMILIES,
                description="Preset Text / Vision-Language encoder stack (or override with Custom HF Repo / Local Path below).",
            ),
            ParamSpec(
                name="model_repo_or_path",
                label="HF Repo / Local Path (Optional)",
                kind="string",
                default="",
                placeholder="e.g. Qwen/Qwen3-4B, google/gemma-3-4b-it, or /path/to/model",
                description="Explicit HuggingFace repo ID or local folder. Required for custom LLM/VLM models in Plato's Key calibration.",
            ),
            ParamSpec(
                name="layer_indices",
                label="Hidden Layer(s)",
                kind="string",
                default="-1",
                placeholder="-1 or -1,-4,-8,-12 (multi-layer)",
                description="Transformer hidden layer index (or comma-separated indices for multi-layer Plato's Key extraction).",
            ),
            ParamSpec(
                name="pass_ref_images_to_vlm",
                label="Inject Ref Images into VLM",
                kind="boolean",
                default=True,
                description="When enabled (Qwen3-VL / Qwen2.5-VL), control/reference images are encoded together with the prompt inside the VLM. Disable if using Guide Latents Only.",
            ),
            ParamSpec(
                name="quantization",
                label="Precision / Quant",
                kind="select",
                default="bf16",
                options=["bf16", "fp8", "nf4", "fp16"],
                description="Compression of the frozen text encoder weights to save VRAM (fp8 or nf4; honoured by FLUX.2 Klein).",
            ),
            ParamSpec(
                name="layer_offload",
                label="Offload Layer by Layer",
                kind="boolean",
                default=False,
                description="Keep the encoder in system memory and send one layer at a time to the GPU: slower encoding, very little VRAM (FLUX.2 Klein).",
            ),
            ParamSpec(
                name="cache_embeddings",
                label="Cache to Disk",
                kind="boolean",
                default=True,
                description="Pre-computes and caches text embeddings to disk so the encoder can be unloaded before training.",
            ),
            ParamSpec(
                name="max_tokens",
                label="Max Tokens",
                kind="integer",
                default=256,
                min=77,
                max=1024,
                description="Maximum prompt token length.",
            ),
        ],
    )


@register_node
class VAENode(BaseNode):
    spec = NodeSpec(
        type="vae_encoder",
        title="VAE Encoder",
        category="Encoders",
        icon="layers",
        accent="#818cf8",
        description="Encodes RGB images or video clips into latent tensors (H3 Image VAE, Qwen-Image-2.1 VAE, FLUX.2 VAE, LTX-2.5/Wan video VAE).",
        inputs=[
            PortSpec(id="media", label="Target Media", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="guide", label="Guide Media", port_type=PortType.GUIDE_BATCH, required=False),
        ],
        outputs=[
            PortSpec(id="latent", label="Target Latent", port_type=PortType.LATENT),
        ],
        params=[
            ParamSpec(
                name="vae_type",
                label="VAE Architecture",
                kind="select",
                default=_VAE_OPTIONS[0],
                options=_VAE_OPTIONS,
                option_groups=_VAE_FAMILIES,
                description="Model-matched VAE encoder that maps pixel images/videos into the backbone's latent space.",
            ),
            ParamSpec(
                name="vae_repo_or_path",
                label="Custom VAE Path / Repo (Optional)",
                kind="string",
                default="",
                placeholder="Blank = auto-download to Models Dir, or /path/to/vae.safetensors",
                description="Leave blank to auto-download into your configured Models Directory, or enter an explicit local .safetensors / folder / HF repo path.",
            ),
            ParamSpec(
                name="vae_dtype",
                label="VAE Precision",
                kind="select",
                default="bf16",
                options=["bf16", "fp16", "fp32"],
                description="Precision for VAE encoding (fp32 avoids rare NaNs on legacy VAEs; bf16 is fast and stable for H3/Flux/Wan).",
            ),
            ParamSpec(
                name="tiling",
                label="Spatial/Temporal Tiling",
                kind="boolean",
                default=True,
                description="Splits high-res images or long video clips into tiles to prevent VRAM OOM during encoding.",
            ),
            ParamSpec(
                name="slicing",
                label="Batch Slicing",
                kind="boolean",
                default=True,
                description="Encodes one sample at a time inside a batch to minimize peak VAE memory.",
            ),
            ParamSpec(
                name="cache_latents",
                label="Cache Latents",
                kind="boolean",
                default=True,
                description="Allows downstream Latent Cache to persist encoded latents to disk.",
            ),
        ],
    )


@register_node
class VAEDecoderNode(BaseNode):
    spec = NodeSpec(
        type="vae_decoder",
        title="VAE Decoder",
        category="Encoders",
        icon="sparkles",
        accent="#6366f1",
        description="Decodes latent tensors or denoised x0 predictions back into RGB Images/Videos for DINOv3, MediaPipe FaceMesh, VLM Reward Judge, or live visual previews.",
        inputs=[
            PortSpec(id="prediction", label="Model Pred", port_type=PortType.PREDICTION, required=False),
            PortSpec(id="latent", label="Latent Tensor", port_type=PortType.LATENT, required=False),
        ],
        outputs=[
            PortSpec(id="media", label="Decoded RGB Media", port_type=PortType.MEDIA_BATCH),
        ],
        params=[
            ParamSpec(
                name="vae_type",
                label="VAE Architecture",
                kind="select",
                default=_VAE_OPTIONS[0],
                options=_VAE_OPTIONS,
                option_groups=_VAE_FAMILIES,
                description="Matching VAE decoder used to reconstruct RGB pixels from latent space.",
            ),
            ParamSpec(
                name="vae_repo_or_path",
                label="Custom VAE Path / Repo (Optional)",
                kind="string",
                default="",
                placeholder="Blank = auto-download to Models Dir, or /path/to/vae.safetensors",
                description="Leave blank to auto-download into your configured Models Directory, or specify a local .safetensors / folder path.",
            ),
            ParamSpec(
                name="decode_every_n_steps",
                label="Live Decode Every N Steps",
                kind="integer",
                default=1,
                min=1,
                max=500,
                description="Set to 1 to visually decode and stream what the model is learning on every single step (or higher to save GPU time).",
            ),
            ParamSpec(
                name="differentiable",
                label="Differentiable (Backprop)",
                kind="boolean",
                default=False,
                description="Enable gradients through the VAE decoder when feeding pixel-space losses (LPIPS / DINOv3 / FaceMesh). Keep off for VLM/preview-only decoding.",
            ),
            ParamSpec(
                name="tiling",
                label="Tiled Decoding",
                kind="boolean",
                default=True,
                description="Reduces VRAM usage when decoding high-resolution images or multi-frame video latents.",
            ),
        ],
    )


@register_node
class PlatosKeyNode(BaseNode):
    spec = NodeSpec(
        type="platos_key",
        title="Plato's Key Calibrator",
        category="Encoders",
        icon="key",
        accent="#f59e0b",
        description="Calibrates a closed-form Plato's Key (.safetensors) aligning a Donor LLM/VLM/Text Encoder to a Target Encoder (Orthogonal Procrustes SVD or Ridge Regression) — with optional PK-LoRA / Visual Adapter joint refinement.",
        inputs=[
            PortSpec(id="donor_encoder", label="Donor LLM / VLM", port_type=PortType.CONDITIONING),
            PortSpec(id="target_encoder", label="Target LLM / VLM", port_type=PortType.CONDITIONING, required=False),
            PortSpec(id="text", label="Calibration Text / Prompts", port_type=PortType.TEXT_BATCH),
            PortSpec(id="media", label="Visual / VLM Media (Opt.)", port_type=PortType.MEDIA_BATCH, required=False),
            PortSpec(id="lora", label="PK-LoRA / Visual Adapter (Opt.)", port_type=PortType.LORA, required=False),
            PortSpec(id="device", label="GPU Target", port_type=PortType.DEVICE, required=False),
        ],
        outputs=[
            PortSpec(id="conditioning", label="Aligned Conditioning", port_type=PortType.CONDITIONING),
            PortSpec(id="metrics", label="Key Quality Metrics", port_type=PortType.METRICS),
        ],
        params=[
            ParamSpec(
                name="feature_backend",
                label="Encoder Backend",
                kind="select",
                default="auto",
                options=["auto", "native", "transformers"],
                description="Auto picks native PyTorch for Qwen3 / Qwen3-VL and the optional Transformers backend for any other model, separately for donor and target. Transformers needs the inference extra and offloads layers to CPU RAM when the model is larger than the GPU. Visual features are not transferred.",
            ),
            ParamSpec(
                name="export_variant",
                label="Key Variant",
                kind="select",
                default="linear",
                options=["linear", "pk_lora", "pk_lora_vision", "vision_adapter", "pk_lora_token"],
                description="Linear projection, native text LoRA, or a bundle with a visual projection and vision tower LoRA.",
            ),
            ParamSpec(name="text_base_key_path", label="Linear Text Key", default="",
                      kind="string", visible_when={"export_variant": ["pk_lora_token"]},
                      description="Existing token-aligned linear Plato's Key. The text projection stays frozen."),
            ParamSpec(name="text_warm_start_key", label="Text Adapter Warm Start", default="",
                      kind="string", visible_when={"export_variant": ["pk_lora_token"]},
                      description="Optional existing text adapter with the same rank and donor layers."),
            ParamSpec(name="text_targets_folder", label="Token Alignment Targets", default="",
                      kind="string", visible_when={"export_variant": ["pk_lora_token"]},
                      description="Folder with prompts.json and targets.safetensors, with explicit fit and validation splits."),
            ParamSpec(name="text_adapter_steps", label="Text Adapter Steps", default=600,
                      kind="integer", min=1, max=50000, visible_when={"export_variant": ["pk_lora_token"]}),
            ParamSpec(name="text_adapter_lr", label="Text Adapter Learning Rate", default=0.00003,
                      kind="number", min=0.000001, max=0.1, step=0.000001,
                      visible_when={"export_variant": ["pk_lora_token"]}),
            ParamSpec(name="text_validate_every", label="Validate Every (Steps)", default=150,
                      kind="integer", min=1, max=50000, visible_when={"export_variant": ["pk_lora_token"]}),
            ParamSpec(name="text_adapter_blocks", label="Text Adapter Blocks", default=1,
                      kind="integer", min=1, max=16, visible_when={"export_variant": ["pk_lora_token"]},
                      description="Number of deepest full-attention blocks to adapt with LoRA (e.g. 4-6 covers all tapped layers for multilingual speech)."),
            ParamSpec(name="text_speech_weight", label="Speech Quote Weight", default=1.0,
                      kind="number", min=1.0, max=20.0, step=0.5, visible_when={"export_variant": ["pk_lora_token"]},
                      description="Extra loss weight on quoted speech spans (\"...\", “...”, 「...」, «...») across all languages."),
            ParamSpec(name="text_cosine_weight", label="Token Cosine Loss Weight", default=0.0,
                      kind="number", min=0.0, max=20.0, step=0.1, visible_when={"export_variant": ["pk_lora_token"]},
                      description="Per-token cosine alignment loss weight to preserve phonetic direction."),
            ParamSpec(name="text_rl_alignment", label="RL Advantage Alignment (GRPO)", default=False,
                      kind="boolean", visible_when={"export_variant": ["pk_lora_token"]},
                      description="Enable reward-guided hard-example sampling and group-normalized token advantage weighting."),
            ParamSpec(name="text_rl_temperature", label="RL Sampling Temperature", default=1.0,
                      kind="number", min=0.05, max=10.0, step=0.05, visible_when={"export_variant": ["pk_lora_token"]},
                      description="Lower temperature focuses more aggressively on the hardest prompts/languages."),
            ParamSpec(
                name="vision_base_key_path",
                label="Existing Linear Key",
                kind="string",
                default="",
                visible_when={"export_variant": ["vision_adapter"]},
                description="Reuse an existing linear Plato's Key and train only the vision adapter. Export to a separate file.",
            ),
            ParamSpec(
                name="vision_dataset_path",
                label="Vision Calibration Folder",
                kind="string",
                default="",
                description="Optional folder override. Leave blank to use images from the calibration dataset. Both vision towers see the same images. Vision-only adapters require a connected Target encoder even with pre-computed text states.",
            ),
            ParamSpec(
                name="allow_synthetic_calibration",
                label="Synthetic Dry-Run (random data)",
                kind="boolean",
                default=False,
                description="Calibrates on random tensors to test the pipeline. The exported key is useless for real models.",
            ),
            ParamSpec(
                name="solver",
                label="Alignment Solver",
                kind="select",
                default="ridge_norm",
                options=["procrustes", "ridge", "ridge_norm", "procrustes_pk_lora"],
                description="Closed-form Orthogonal Procrustes (SVD), Ridge Regression (matches anisotropic outlier channels), Ridge + Variance Norm, or Procrustes + PK-LoRA gradient refinement.",
            ),
            ParamSpec(
                name="alignment_mode",
                label="Token / Span Alignment",
                kind="select",
                default="auto",
                options=["auto", "token", "word", "char_overlap", "sentence"],
                description="Auto uses exact token alignment for same-family tokenizers (e.g. Qwen3.5->Qwen3.5) and word/char_overlap for cross-family (e.g. Gemma->Qwen3-VL).",
            ),
            ParamSpec(
                name="ridge_lambda",
                label="Ridge Regularization (λ)",
                kind="number",
                default=10.0,
                min=0.01,
                max=10000.0,
                step=1.0,
                visible_when={"solver": ["ridge", "ridge_norm"]},
                description="L2 regularization strength for closed-form Ridge solver (10.0 works well for 5120-dim H3/Qwen3 spaces).",
            ),
            ParamSpec(
                name="target_source",
                label="Target States",
                kind="select",
                default=TARGET_SOURCES[0],
                options=list(TARGET_SOURCES),
                description="Pre-computed: a target model's token states published with their prompts on Hugging "
                            "Face (the default is MiniMax-H3's Qwen3-VL-32B, 25 languages); no Target encoder or "
                            "Dataset Loader is needed and the target model never loads. Donor tokens are matched to "
                            "the target's by character overlap.",
            ),
            ParamSpec(
                name="precached_dataset",
                label="Target States Dataset",
                kind="string",
                default="Alissonerdx/PlatosKey-H3-Calibration-Dataset",
                visible_when={"target_source": [TARGET_SOURCES[1]]},
                description="Hugging Face dataset with <folder>/text_<set>.jsonl (prompt, token_start, token_end) and "
                            "<folder>/text_<set>.safetensors (prompt_embeds) for each set.",
            ),
            ParamSpec(
                name="precached_folder",
                label="Folder in the Dataset",
                kind="string",
                default="precached_h3_32b",
                visible_when={"target_source": [TARGET_SOURCES[1]]},
                description="The folder of the dataset that holds the text_<set> files.",
            ),
            ParamSpec(
                name="precached_tokenizer",
                label="Target Tokenizer",
                kind="string",
                default="Qwen/Qwen3-VL-32B-Instruct",
                visible_when={"target_source": [TARGET_SOURCES[1]]},
                description="The repository whose tokenizer.json produced the target tokens (only that file is downloaded).",
            ),
            ParamSpec(
                name="precached_languages",
                label="Prompt Sets",
                kind="string",
                default="all",
                visible_when={"target_source": [TARGET_SOURCES[1]]},
                description="Sets separated by commas, as named in the dataset (en, zh, pt, ref2va...). 'all' stands "
                            "for the 25 languages of the default dataset. Prompts are shared evenly between sets.",
            ),
            ParamSpec(
                name="max_prompts",
                label="Calibration Prompts",
                kind="integer",
                default=256,
                min=4,
                max=20000,
                description="Maximum number of prompts/captions loaded from Dataset Loader (JSON/JSONL/TXT/HF) to calibrate the key.",
            ),
            ParamSpec(
                name="sequential_load",
                label="Sequential VRAM Offload",
                kind="boolean",
                default=True,
                description="Loads Donor encoder -> extracts hidden states -> frees VRAM -> loads Target encoder. Cuts peak VRAM in half.",
            ),
            ParamSpec(
                name="train_visual_adapter",
                label="Joint Visual / PK-LoRA Refinement",
                kind="boolean",
                default=False,
                description="Optional: when Visual Media or a LoRA/Adapter is connected, runs gradient refinement after closed-form calibration.",
            ),
            ParamSpec(
                name="pk_lora_steps",
                label="PK-LoRA Refinement Steps",
                kind="integer",
                default=50,
                min=1,
                max=50000,
                visible_when={"solver": ["procrustes_pk_lora"]},
                description="Number of gradient-descent refinement steps after closed-form Procrustes/Ridge initialization (closed-form alone needs 0 gradient steps).",
            ),
            ParamSpec(
                name="pk_lora_lr",
                label="PK-LoRA Learning Rate",
                kind="number",
                default=0.0002,
                min=0.00001,
                max=0.1,
                step=0.0005,
                visible_when={"solver": ["procrustes_pk_lora"]},
                description="Learning rate for optional PK-LoRA / Visual Adapter refinement.",
            ),
            ParamSpec(
                name="save_dtype",
                label="Key Save Dtype",
                kind="select",
                default="float16",
                options=["float16", "float32", "bfloat16"],
                description="Precision of the exported Plato's Key .safetensors file (platos_key_v1 format, directly compatible with ComfyUI-H3-Text-Encoders).",
            ),
            ParamSpec(
                name="output_path",
                label="Output Key (.safetensors)",
                kind="string",
                default="./workspace/platos_keys/platos_key.safetensors",
                placeholder="./workspace/platos_keys/gemma4_to_qwen3_32b.safetensors",
                description="Destination path for the calibrated Plato's Key .safetensors file.",
            ),
        ],
    )
