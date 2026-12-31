"""Model, encoder, model tool and AI loop nodes."""

_RANKS = {
    "fixed rank": "The same rank for every layer.",
    "frobenius norm kept": "The smallest rank per layer that keeps the chosen share of the change.",
    "singular value ratio": "Keeps singular values above a fraction of the largest.",
}

_PRESETS = ("The preset tells the node which network and file layout to load. A training always uses its model's own "
            "encoders, so a preset of another family is reported as a mismatch.")

_PATCHES = {
    "1x2x2": "The model's own token: one latent step and 2 x 2 latent pixels (no change).",
    "2x2x2": "Two latent steps per token (inside one 17-frame VAE block): half the tokens, about 4x cheaper attention "
             "and half the activation memory.",
    "1x4x4": "2 x 2 native patches in space per token: a quarter of the tokens. Needs sides that are multiples of 64 px.",
    "2x4x4": "Two latent steps and 2 x 2 native patches: an eighth of the tokens. Needs sides that are multiples of 64 px.",
}

HELP = {
    "spatial_key": {
        "params": {},
        "options": {
            "start": {"ridge": "Solved from paired states of the frozen model, without gradients: the best linear start.",
                      "zero": "No linear part: the blocks learn everything by training."},
        },
    },
    "patch_plan": {
        "params": {},
        "options": {
            "fine_patch": {k: _PATCHES[k] for k in ("1x2x2", "2x2x2", "1x4x4")},
            "conditioning_mix": {
                "dataset": "Every clip keeps the references and guides of the dataset.",
                "mixed_t2v_fl2va_ref2va": "Clips take turns as text only, first frame, and one reference picture cut from the clip.",
            },
            "coarse_patch": {"none": "One size for every step.", **{k: _PATCHES[k] for k in ("2x2x2", "1x4x4", "2x4x4")}},
        },
    },
    "lora_adapter": {
        "params": {"rank": "When resuming, a different rank resizes the saved factors and resets the optimizer. "
                           "Keep the same adapter type. OFT and Full (diff) do not use rank."},

        "options": {
            "adapter_type": {
                "LoRA": "Two thin matrices (rank r) whose product is the weight change. Small files, the most "
                        "compatible format. Rank and Alpha: change size and strength (alpha / rank).",
                "DoRA": "LoRA plus a trained length per weight column (weight decomposition): often closer to full "
                        "fine-tuning at the same rank; somewhat slower.",
                "LoHa": "LyCORIS: element-wise product of two LoRA pairs, so a much higher effective rank for the same "
                        "size. Good for styles. Use a lower rank than LoRA (half or less).",
                "LoKr": "LyCORIS: Kronecker product of a small and a large matrix. Very small files (about 1 MB on "
                        "FLUX.2 4B). Factor sets the small matrix (file size); Rank only matters when small enough to "
                        "split the large one, and Alpha only acts then.",
                "GLoRA": "LyCORIS: one low rank change of the layer's input and one of its output. More expressive "
                         "than LoRA, larger files.",
                "OFT": "LyCORIS: trained rotations of blocks of the output. Keeps the model's feature lengths, so it "
                       "drifts less and holds up at high strength. Factor is the block size; Rank and Alpha are not used.",
                "IA3": "LyCORIS: a gain per input channel. The layer's input is amplified instead of its weight "
                       "changed, so the file is tiny and there is no weight form to merge back. Rank, Alpha and "
                       "Factor are not used.",
                "BOFT": "LyCORIS: the weight change stays orthogonal, with a butterfly structure (a Kronecker "
                        "product of 2x2 rotations), which keeps the model's feature lengths and the file small. "
                        "Factor is the butterfly block size and Rank is the low rank pair under it.",
                "Full (diff)": "The whole change of each targeted weight. Most capacity, files as large as those layers; "
                               "aim it at a few blocks with Target Blocks.",
                "Full Fine-Tune": "Training every weight of the model.",
            },
            "export_format": {
                "comfyui": "ComfyUI key names (diffusion_model.*). The native trainer always writes this layout today.",
                "diffusers": "diffusers / PEFT key names (lora_A / lora_B).",
                "ai_toolkit": "ai-toolkit key names.",
                "musubi": "musubi-tuner key names.",
            },
        },
    },
    "dit_model": {
        "options": {
            "architecture": {
                "MiniMax-H3-Image": "MiniMax-H3 picture model (MoE): text to image and multi reference edits.",
                "MiniMax-H3-Video-Ref2VA": "MiniMax-H3 video with N references (pictures, clips, audio) to video and audio.",
                "MiniMax-H3-Video-FL2VA": "MiniMax-H3 video from first and last frame to video and audio.",
                "FLUX.2-Klein-9B": "FLUX.2 Klein base 9B: higher quality, needs about twice the memory of 4B. Gated.",
                "FLUX.2-Klein-4B": "FLUX.2 Klein base 4B: light and fast; trains on 6 to 12 GB cards with the low memory templates.",
                "Qwen-Image-2.1": "Qwen-Image 2.1: strong text rendering, RGBA and reference edits.",
                "MOSS-Image": "MOSS-Image: Qwen3.5 text encoder, good typography.",
                "LTX-2.5": "LTX-2.5 text to video with audio. Gated.",
                "MAGI-2": "MAGI-2 (482B MoE): 40-layer audio-video DiT with 16-head 256-expert MoE, 48ch Wan2.2 video VAE, EAR stereo audio, and Qwen3.5-27B text encoder (streamed W4A8 ConvRot256).",
                "Z-Image-Turbo": "Z-Image Turbo (6B): fast 8-step single-stream DiT with Qwen3-4B text encoder and 16ch KL VAE.",
                "Z-Image": "Z-Image Base (6B): un-distilled single-stream DiT with Qwen3-4B text encoder and 16ch KL VAE.",
                "Ideogram-4": "Ideogram 4 (12B): 34-block single-stream DiT with 13-layer Qwen3-VL-8B conditioning and FLUX.2 32ch VAE.",
                "Ideogram-4.6": "Ideogram 4.6 dev (9.3B): 34-block single-stream DiT for text-to-image and precise multi-reference image editing (512ch 4x4 ref latents, 13-layer Qwen3-VL-8B, FLUX.2 32ch VAE; BF16 & INT8 ConvRot).",
            },
            "model_source": {"huggingface_auto": "Downloads the official files (or uses ComfyUI files mapped in local_files.json).",
                             "local_safetensors_or_folder": "A file or folder you point to."},
            "magi2_version": {
                "w4a8": "W4A8, 275 GB: the closest to the original model, and the default. Needs no extra package.",
                "entropack_perexpert_3.4b": "Per-Expert EntroPack 3.4 bits, 217 GB (chunk=32, 8b trunk): beats W4A8 in quality at -39 GB.",
                "entropack_perexpert_3b": "Per-Expert EntroPack 3 bits, 193 GB (chunk=32, 8b trunk).",
                "entropack_perexpert_2.2b": "Per-Expert EntroPack 2.2 bits, 147 GB (137 GiB): fits 100% resident in a B200 183 GB GPU.",
                "entropack_perexpert_1.8b": "Per-Expert EntroPack 1.8 bits, 124 GB (115 GiB): fits 100% resident in an H200 144 GB GPU.",
                "entropack_3.4b": "EntroPack 3.4 bits, 213 GB. The EntroPack versions need the 'entropack' package and an NVIDIA GPU.",
                "entropack_3b": "EntroPack 3 bits, 190 GB.",
                "entropack_2.3b": "EntroPack 2.3 bits, 149 GB.",
                "qtip_2bit": "QTIP 2 bits, 137 GB. Needs no extra package.",
                "entropack_2b": "EntroPack 2 bits, 131 GB.",
                "entropack_1.7b": "EntroPack 1.7 bits, 114 GB.",
                "qtip_15_mix": "QTIP, a mix of 1.5 and 2 bits, 113 GB: the smallest. Needs no extra package.",
            },
            "quantization": {
                "none (bf16)": "Original precision: best quality, most memory.",
                "int8convrot": "ComfyUI int8 with rotation (ConvRot): about half the memory, very close to bf16.",
                "w4a8": "4 bit codebook weights with int8 activations and ConvRot256: streamed ComfyUI W4A8 layout used by MAGI-2.",
                "entropack": "Keeps MAGI-2 in EntroPack: the smallest files. Needs the 'entropack' package and an NVIDIA GPU.",
                "fp8_e4m3": "8 bit float weights: half the memory, small quality cost.",
                "fp8_scaled": "fp8 with per-tensor scales, as ComfyUI publishes them.",
                "nf4 (QLoRA)": "4 bit NormalFloat: a quarter of the memory, larger quality cost.",
                "qint8 (quanto)": "optimum-quanto int8.",
            },
            "offload_strategy": {
                "none": "Everything stays on the GPU: fastest.",
                "block_swap_cpu": "Keeps some blocks in system memory and moves each in when needed (Block Swap Layers). "
                                  "Slower, much less GPU memory.",
                "layer_offload_pinned": "Block swapping from pinned memory: faster transfers, uses more locked RAM.",
                "cpu_offload_optimizer": "Optimiser states in system memory.",
                "sequential_cpu_offload": "Every block swapped: the least GPU memory and the slowest.",
            },
            "guide_rope_layout": {"overlap": "Guide frames share the positions of the frames they guide.",
                                  "sidecar": "Guide frames get positions of their own, beside the video."},
            "fl2va_anchor_mode": {"first_only": "Not available yet: training always gives the first and last frames.",
                                  "first_and_last": "First and last frames are given (what training does).",
                                  "last_only": "Not available yet: training always gives the first and last frames."},
            "grad_checkpoint_mode": {
                "full": "Every block recomputes its activations in the backward pass: least memory, slowest.",
                "auto": "Chooses from the free memory after the weights and the picture size: off, half or full.",
                "partial_50": "Half of the blocks recompute: a middle ground.",
                "partial_25": "A quarter of the blocks recompute: faster, more memory.",
            },
        },
    },
    "text_encoder": {
        "params": {"encoder_arch": _PRESETS},
        "options": {
            "readout_mode": {
                "hidden_states": "Hidden states of the chosen layer(s): prompt conditioning, Plato's Key donor/target.",
                "grounding_heads": "For VLMs with native pointing / segmentation heads (Molmo-3): per-instance query "
                                   "states, the soft native mask and the presence probability, read in one forward pass "
                                   "without generating text. Feeds a Tensor Adapter in 'grounding_prompt_tokens' mode.",
            },
        },
    },
    "vae_encoder": {
        "options": {"vae_dtype": {"bf16": "Usual choice.", "fp16": "Slightly finer, can overflow on bright pictures.",
                                  "fp32": "Exact, twice the memory."}},
    },
    "segmentation_model": {
        "options": {
            "family": {"SAM 3.1": "SAM 3.1 detector (the Multiplex checkpoint's detector part).",
                       "SAM 3": "SAM 3 detector (same architecture, older weights)."},
        },
    },
    "tensor_adapter": {
        "options": {
            "adapter_kind": {"conv1x1_proj": "A 1x1 convolution mapping channels.",
                             "mlp_connector": "A small two layer network per position.",
                             "perceiver_resampler": "Cross-attention to a fixed number of learned tokens.",
                             "spatial_pixel_unshuffle": "Trades spatial size for channels (no weights).",
                             "pad_or_slice": "Adds zero channels or drops extra ones (no weights).",
                             "grounding_prompt_tokens": "Turns a VLM encoder's grounding-heads readout (instance states, soft mask, "
                                                        "presence) into prompt tokens and a zero-initialised dense prior for a "
                                                        "Segmentation Model. The only part that learns in that graph."},
            "spatial_scale": {"1.0 (Keep)": "Same size.", "0.5 (Downsample 2x)": "Half size.",
                              "2.0 (Upsample 2x)": "Double size.", "0.25 (Downsample 4x)": "Quarter size."},
            "norm_layer": {"rmsnorm": "RMS normalisation.", "layernorm": "Layer normalisation.",
                           "groupnorm": "Group normalisation.", "none": "No normalisation."},
            "init_method": {"xavier_uniform": "Random start of balanced scale.",
                            "zero_init": "Starts as a zero output.",
                            "identity_pad": "Starts as the identity on the shared channels."},
        },
    },
    "platos_key": {
        "options": {
            "target_source": {
                "Target encoder": "States of the encoder connected to Target, on the Dataset Loader's prompts.",
                "Pre-computed target states (Hugging Face)": "A target model's states published with their prompts "
                                                             "(default: MiniMax-H3's Qwen3-VL-32B): no Target encoder, "
                                                             "no dataset, the target model never loads.",
            },
            "feature_backend": {"auto": "Native for Qwen3 / Qwen3-VL, Transformers for any other model, chosen per encoder.",
                                "native": "LatentFlow's own PyTorch Qwen3 / Qwen3-VL encoders.",
                                "transformers": "Any model transformers can run (optional dependency, inference only)."},
            "export_variant": {
                "linear": "A single linear map (ridge or Procrustes): no training, tiny file.",
                "pk_lora": "Linear map plus a trained LoRA on the donor's text layers. Experimental: check the held-out "
                           "error in the log, it must be lower than the linear key's.",
                "pk_lora_vision": "pk_lora plus a vision projection and a LoRA on the vision tower, for reference pictures.",
                "vision_adapter": "A linear text key plus a vision projection and vision tower LoRA. Connect both vision encoders, even when text states are pre-computed.",
                "pk_lora_token": "Token reference alignment with a frozen linear text key and a trained text LoRA. Requires paired target states and a Transformers donor.",
                "h3_swap_roles": "Experimental contextual source and replacement tagger for single swaps. Uses a labeled instruction JSONL and frozen H3 input embeddings. See [H3 self binding](./H3_SELF_BINDING.md).",
                "h3_self_binding": "Experimental residual ridge on the same frozen H3 encoder. Use a paired JSONL manifest. See [H3 self binding](./H3_SELF_BINDING.md).",
                "spanflow_v2": "Plato's Key v2 Span-Flow Transformer: purified per-channel standardized Ridge + span-position cross-tokenizer resampling + 2-block residual Conv1d/Self-Attention SwiGLU (~3-5 min, zero donor LoRAs).",
                "spatial_grounding_sam3": "SuperSAM Spatial Grounding + Ref-ID Instance Bridge connecting a VLM (e.g. Molmo-3 4B) directly into SAM 3 / SAM 3.1 via pure internal states.",
            },
            "spatial_architecture": {
                "v12_openworld_28x28": "SuperSAM v12: decoupled Ref-Only vs Open-World Text-Only heads, causal dual-readout (add_generation_prompt=True), and SAM-guided 28x28 residual refiner.",
                "v92_ref_14x14": "Classic SuperSAM v9.2: 14x14 Reference-Image Re-ID + closed-set spatial bridge.",
            },
            "spatial_sam_refiner_res": {
                "28": "SAM-guided 28x28 zero-initialized residual conv refiner fusing VLM 14x14 attention with SAM 3.1 image features (recommended for v12).",
                "14": "Raw 14x14 VLM cross-attention without the SAM 28x28 refiner (v11 baseline).",
            },
            "solver": {"procrustes": "Best rotation between the spaces: keeps geometry, needs equal widths.",
                       "ridge": "Least squares with a penalty: any widths.",
                       "ridge_norm": "Ridge on normalised features: the usual best choice.",
                       "procrustes_pk_lora": "Procrustes start refined by a low rank correction."},
            "alignment_mode": {"auto": "Chooses from the tokenisers.",
                               "token": "Token by token (same tokenizer only).",
                               "word": "Averages over words.",
                               "char_overlap": "Matches tokens by the characters they cover (different tokenizers).",
                               "sentence": "One mean vector per prompt: robust, least detail."},
            "save_dtype": {"float16": "Half size.", "float32": "Exact.", "bfloat16": "Half size, wider range."},
        },
    },
    "vlm_critic": {
        "params": {
            "model_precision": "Weights of the local model: bf16 as published, int8 for about half the memory.",
            "model_name": "Model id for the chosen provider (Hugging Face repo, Ollama tag or API model).",
            "api_key": "Key for API providers (blank: the one under Integrations or the environment).",
            "trigger_prefix": "Text put before every caption written (your trigger word).",
            "rubric": "Instruction sent with each picture: how to caption or score.",
            "eval_every": "In RL, how often the judge scores samples.",
        },
        "options": {
            "model_precision": {"bf16": "As published.", "int8": "About half the memory, small quality cost."},
            "role": {"dataset_curator": "Scores each picture 0 to 10; connect to Dataset Filter to drop low scores.",
                     "rl_reward_judge": "Scores generated samples as the reward of reinforcement learning.",
                     "auto_captioner": "Writes a caption for each picture."},
            "provider": {
                "local_native": "LatentFlow's own Qwen3-VL in PyTorch on your GPU.",
                "local_transformers": "Any vision model through transformers on your GPU (optional dependency).",
                "local_ollama": "An Ollama server on this machine.",
                "local_lmstudio": "An LM Studio server on this machine.",
                "local_qwen35_9b": "An OpenAI-compatible server on port 8010 serving Qwen3.5 9B.",
                "local_vllm": "A vLLM server on port 8010.",
                "openai": "OpenAI API (key under Integrations).",
                "anthropic_claude": "Anthropic API (key under Integrations).",
                "google_gemini": "Google Gemini API.",
            },
        },
    },
    "lora_extract": {
        "params": {"rank": "Fixed rank, or the largest allowed for the automatic methods.",
                   "minimum_change": "Layers that changed less than this (relative) are left out."},
        "options": {"method": _RANKS},
    },
    "lora_resize": {"params": {"rank": "Fixed rank, or the largest allowed for the automatic methods."},
                    "options": {"method": _RANKS}},
    "lora_merge": {"params": {"strength": "Multiplier of the LoRA when written into the model (1: as trained)."}},
    "model_file": {"params": {"path": "A .safetensors file (pick it with the folder icon), a folder holding a sharded model "
                                       "(model-00001-of-0000N.safetensors with its index), or a Hugging Face repository id such as "
                                       "Qwen/Qwen4-35B-A3B, downloaded to the Hugging Face cache. ComfyUI files are supported."}},
    "model_quantize": {
        "options": {"target": {
            "ComfyUI / LatentFlow": "ComfyUI's quantized layout (comfy_quant markers), also read by LatentFlow's native models. "
                                    "Mixture-of-experts banks load in ComfyUI's MoEExperts.",
            "Hugging Face (compressed-tensors)": "The compressed-tensors layout loaded by transformers (with the "
                                                 "compressed-tensors package) and vLLM: needs a model folder or repository "
                                                 "with config.json, quantizes linear layers only (W8A8, W4A8, W4A16, int8, "
                                                 "fp8 or nvfp4; no ConvRot) and records the scheme in config.json.",
        }, "format": {
            "int8 ConvRot (ComfyUI)": "int8 with a rotation that spreads outliers: about half the size, very close to bf16.",
            "int8 (ComfyUI)": "Plain per-channel int8.",
            "nvfp4 (ComfyUI)": "4 bit floats in blocks of 16 with fp8 block scales and one tensor scale: about a quarter of "
                               "bf16, less exact than int8. Fast on Blackwell GPUs in ComfyUI; LatentFlow expands it on any GPU.",
            "fp8 e4m3": "8 bit float.",
            "bf16": "16 bit brain float.",
            "fp16": "16 bit half precision.",
            "W8A8 int": "int8 weights, one scale per output channel; activations are quantized to int8 per token when run. "
                        "ComfyUI: int8 with ConvRot.",
            "W6A8 int": "6 bit weights in groups of 16 (ComfyUI, ConvRot): about 40% of bf16, nearly lossless. Needs comfy-kitchen.",
            "W5A8 int": "5 bit weights in groups of 16 (ComfyUI, ConvRot). Needs comfy-kitchen.",
            "W4A8 int": "4 bit weights with int8 activations. ComfyUI: a learned 16 level codebook in groups of 16 with ConvRot "
                        "(needs comfy-kitchen); Hugging Face: symmetric int4 in groups of 128. Use GPTQ.",
            "W3A8 int": "3 bit weights, 8 level codebook in groups of 16 (ComfyUI, ConvRot): the smallest; GPTQ strongly advised. "
                        "Needs comfy-kitchen.",
            "W4A4 int ConvRot": "4 bit weights and 4 bit activations with ConvRot, one scale per output channel (ComfyUI). "
                                "Expert banks use W4A8, which ComfyUI's MoEExperts loads.",
            "W4A16 int": "4 bit weights in groups of 128, activations stay 16 bit (Hugging Face / vLLM only).",
            "QuIP# E8P 2-bit": "2 bit E8 lattice vector quantization with ConvRot256 and optional Hessian LDLQ (ComfyUI): ~2.25 bpw for large MoE models.",
            "QTIP TCQ 2-bit": "2 bit trellis-coded vector quantization (L=10, S=64) with ConvRot256 and optional Hessian LDLQ (ComfyUI): ~2.125 bpw, fast Blackwell Triton unpack.",
            "Dynamic {1,2,4}-bit QTIP": "Mixed-precision MoE format (ComfyUI): keeps top router-energy experts in W4A8, middle experts in QTIP 2-bit, and cold experts in 1-bit block-8 LDLQ (~2.1 bpw average).",
        }, "rounding": {
            "Round to nearest": "Each weight takes the nearest representable value. Fast, needs only the weights.",
            "GPTQ (calibrated)": "Runs the model block by block on sample text (transformers, on the GPU) and rounds each "
                                 "layer so its outputs change least, mixture-of-experts banks included. Needs a model folder "
                                 "or repository; layers outside the transformer blocks are rounded to nearest.",
        }, "embedding_tables": {
            "Keep in float": "Embedding tables are copied as they are (or follow the skip list).",
            "int8 per row": "Large embedding and n-gram tables become int8 with one scale per row: half their size, "
                            "almost no change (they are only looked up). Any reader expands them as weight x weight_scale.",
        }},
    },
    "model_save": {"params": {"output_path": "Where the converted file is written. A sharded model is written to a folder "
                                             "of this name (a .safetensors ending is dropped), with its index and configuration.",
                              "overwrite": "Replace a file of the same name.",
                              "single_file": "Write a sharded model as one .safetensors (the form ComfyUI loads), "
                                             "with the repository it came from in its metadata."}},
}

#: what each list setting decides (its choices are explained in HELP)
LIST_SETTINGS = {
    "vlm_critic": {
        "role": "What the vision model does.",
        "provider": "Where the vision model runs."
    },
    "model_quantize": {
        "format": "Format of the converted matrices.",
        "rounding": "How each weight's value is chosen."
    },
    "lora_extract": {
        "method": "How the rank of each layer is chosen."
    },
    "lora_resize": {
        "method": "How the new rank of each layer is chosen."
    }
}
