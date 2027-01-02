"""Training, optimisation and loss nodes."""

HELP = {
    "prompt_set": {
        "options": {
            "source": {
                "text": "The prompts typed in this node.",
                "file_or_folder": "A .txt or .jsonl file, or a folder with one prompt per .txt file.",
            },
            "layout": {
                "one_per_line": "Every line is a prompt.",
                "blank_line_between": "A prompt can have several lines. An empty line starts the next one.",
            },
        },
    },
    "dmd2_distillation": {
        "options": {
            "learn_phase": {
                "both": "Each step teaches the high or the low half, by chance.",
                "high": "Only the half of the early, noisy steps learns: layout and motion.",
                "low": "Only the half of the late steps learns: texture and detail.",
            },
        },
    },
    "trainer_engine": {
        "params": {
            "stop_mode": "How the length of the run is counted.",
            "max_steps": "Total optimiser steps, including steps already done when resuming.",
            "max_epochs": "Passes over the dataset when Duration Mode is epochs; the step count is worked out from the dataset size.",
            "output_dir": "Folder that receives a subfolder per run with the LoRA files, samples and logs "
                          "(or the files themselves with Separate Folder Per Run off).",
            "per_run_folder": "On by default: every run gets its own subfolder named after the run id. Turn it off to "
                              "write <Output Filename>.safetensors straight into the Output Directory, a path you know "
                              "in advance; the next run with the same name overwrites it. To chain queued trainings "
                              "you can also keep it on and use @latest:<Output Filename> as the next Continue From LoRA.",
            "simulation_mode": "Runs the graph, charts and samples with a fake loss and never writes a checkpoint. "
                               "For demos and checking a workflow; it trains nothing.",
            "output_name": "File name of the saved adapter (step checkpoints get _stepN appended).",
            "save_every_steps": "Writes a checkpoint every N steps (0: only at the end).",
            "save_every_epochs": "With Duration Mode epochs: a checkpoint every N epochs (0: only at the end).",
            "save_optimizer_state": "Also stores the optimiser state, so Resume continues exactly instead of restarting "
                                    "the optimiser. Costs disk space about twice the adapter size or more.",
            "resume_latest": "On by default. Use the latest saved checkpoint from the same tab, base model source and output name. Disable it for a fresh run.",
            "resume_from_checkpoint": "Optional file or run folder that overrides automatic selection. Max Steps includes previous steps. "
                                      "A rank change resizes the weights and starts a fresh optimizer. Switching adapter types is rejected.",
            "precision": "Number format of the forward and backward pass. bf16 is right for every supported model.",
            "distributed_strategy": "How several GPUs share one training.",
            "num_gpus": "GPUs used by the multi GPU strategies (at least 2 for them).",
            "grad_accum": "Adds the gradients of N steps before each update: a larger effective batch for the same memory.",
            "encode_timing": "When the dataset goes through the VAE and text encoder. With a Latent & Embed Cache node every "
                             "encoded item is also saved to disk and reused by later runs, in both modes.",
            "sample_every": "Interval of the live x0 preview in the node (not the Validation Sampler's pictures).",
            "decode_step_preview": "Decodes the model's predicted clean picture during training for the preview. Slower.",
            "preview_decoder": "Which decoder would draw the x0 preview. The native trainer always uses the model's own VAE today.",
            "tiny_ae_repo_or_path": "Tiny autoencoder for fast previews (only for the TAE preview decoders, not used by the native trainer yet).",
            "atlas_trace_every": "Choose Off (default), every step, or every 10, 50 or 100 steps. Frequent capture uses more CPU and temporary RAM. See [Model Atlas](./MODEL_ATLAS.md) for live controls and memory measurements.",
            "track_block_grads": "Records how much each transformer block changes, shown as a heatmap. Small overhead.",
        },
        "options": {
            "encode_timing": {
                "before_training": "Encodes every item before step 1, then unloads the encoders before the model "
                                   "loads. The default: the least VRAM during training.",
                "first_use": "Training starts at once and each item is encoded the first time a step draws it, "
                             "then reused. The encoders stay on the GPU next to the model until every item is "
                             "encoded (more VRAM); early steps are slower. Not with data parallel or Cache-Only Mode.",
            },
            "stop_mode": {"steps": "Stop after Max Steps optimiser steps.",
                          "epochs": "Stop after Max Epochs passes over the data (batch, accumulation and data parallel GPUs included)."},
            "precision": {"bf16": "Brain float 16: the range of fp32 with half the memory. The usual choice.",
                          "fp16": "Half precision with a small range; can overflow without loss scaling.",
                          "fp32": "Full precision: twice the memory and much slower, rarely needed."},
            "distributed_strategy": {
                "single_gpu": "Everything on one GPU.",
                "pytorch_data_parallel": "One copy of the model per GPU, each on different samples; gradients are summed. "
                                         "Faster in proportion to the GPUs, but every GPU needs the full memory. Not combined "
                                         "with auxiliary losses, RL or fused optimisers (Automagic 2/3/4).",
                "pytorch_block_parallel": "The transformer blocks are split across the GPUs: one model that does not fit "
                                          "one card fits several. Not faster (one GPU works at a time); FLUX.2 Klein only.",
            },
            "preview_decoder": {"fast_latent_proj": "A linear projection of the latent: instant, rough colours.",
                                "taeh3_image": "Tiny autoencoder for MiniMax-H3 pictures.",
                                "taeh3_video": "Tiny autoencoder for MiniMax-H3 video.",
                                "full_vae": "The model's own VAE: exact and slowest."},
        },
    },
    "optimizer": {
        "params": {
            "learning_rate": "Size of each update. Adaptive optimisers (Prodigy) ignore it; Automagic uses it as the start.",
            "min_lr": "Lowest learning rate Automagic may reach.",
            "max_lr": "Highest learning rate Automagic may reach.",
            "lr_bump": "How much Automagic (v1, v2) raises or lowers a rate at each step.",
            "ns_steps": "Newton-Schulz iterations Muon uses to orthogonalise each update (5 is standard).",
            "aux_adam_lr": "Learning rate of the AdamW that Muon uses for vectors and biases.",
            "d_coef": "Prodigy: multiplies the learning rate it estimates (below 1: more careful).",
            "safeguard_warmup": "Prodigy: avoids an overestimated rate during warmup.",
            "weight_decay": "Pulls weights towards zero each step; mild regularisation.",
            "grad_clip": "Largest allowed gradient norm; bigger gradients are scaled down (0: no clipping). "
                         "Fused optimisers (Automagic 2/3/4) do not clip.",
        },
        "options": {"optimizer_type": {
            "Automagic": "Adam-like with a learning rate per weight that grows while its updates keep their sign and "
                         "shrinks when they flip. Little tuning needed.",
            "Automagic2": "Ostris' v2: one rate per tensor, factored second moment (less memory), updated during the "
                          "backward pass so the full gradient never exists at once.",
            "Automagic3": "Ostris' v3: the rate follows a vote over the recent signs of each weight's updates. Fused, low memory.",
            "Automagic4": "Ostris' experimental v4: v3 plus smaller, Newton-like steps for weights with large gradients.",
            "Muon": "Orthogonalised momentum for matrices (Newton-Schulz), AdamW for the rest. Needs a learning rate of "
                    "about 1e-3 or more (lower values are raised to 1e-3).",
            "AdamW8bit": "AdamW with 8 bit states (bitsandbytes) when installed, otherwise plain AdamW.",
            "AdamW4bit": "Same as AdamW8bit for now (no 4 bit state yet).",
            "AdamW": "The standard. Two fp32 states per weight.",
            "Prodigy": "Estimates the learning rate by itself (set Learning Rate to 1 or leave it; it is ignored).",
            "ProdigyPlusScheduleFree": "Currently the same as Prodigy.",
            "CAME": "Confidence-guided, memory-efficient (factored states, like Adafactor) with a stability correction.",
            "SOAP": "Currently a Muon-style preconditioned update with ten times the learning rate, not the SOAP paper.",
            "Lion8bit": "Lion (sign of momentum): one state, use a learning rate 3 to 10 times smaller than AdamW. "
                        "8 bit with bitsandbytes, otherwise full precision Lion.",
            "ScheduleFreeAdamW": "Schedule-free AdamW (no decay schedule needed) with the schedulefree package, otherwise AdamW.",
            "Adafactor": "Factored second moment: very little memory. The learning rate is at least 1e-4.",
        }},
    },
    "lr_scheduler": {
        "params": {
            "warmup_steps": "Steps over which the learning rate rises from zero.",
            "min_lr_ratio": "Lowest learning rate as a fraction of the optimiser's.",
            "num_cycles": "Restarts of the cosine curve (cosine_with_restarts).",
            "custom_lr_formula": "Python expression of lr (the base rate), p (progress 0 to 1) and step.",
        },
        "options": {"schedule_type": {
            "constant": "The same rate throughout.",
            "constant_with_warmup": "Warmup, then constant.",
            "cosine": "Warmup, then a half cosine down to Min LR Ratio. A safe default.",
            "cosine_with_restarts": "Cosine that jumps back up Cosine Restart Cycles times.",
            "linear": "Warmup, then a straight line down.",
            "wsd": "Warmup, flat until 80% of the run, then a cosine decay over the last 20% (warmup-stable-decay).",
            "rex": "Reciprocal decay: stays high longer than cosine, then falls.",
            "custom_formula": "Your own expression (no automatic warmup).",
        }},
    },
    "noise_scheduler": {
        "options": {"distribution": {
            "logit_normal": "Most steps at medium noise, few at the extremes (SD3 / FLUX default).",
            "uniform": "Every noise level equally often.",
            "low_noise_focus": "Mostly little noise: details and textures.",
            "clean_end_likeness": "Moves from medium towards low noise as training advances: composition first, "
                                  "likeness and detail at the end.",
            "high_noise_focus": "Mostly heavy noise: composition, pose and layout.",
            "sigmoid_shifted": "Same as logit_normal; use Flow Shift to move it.",
            "beta": "A beta distribution shaped by its alpha and beta settings.",
            "sigma_grid": "Trains on a discrete list of noise levels (sigmas) for few-step distillation (2, 4, 6 or 8 steps), optionally blended with continuous sampling.",
            "custom_formula": "Your own density of t (t = 1 - noise level).",
        }},
    },
    "custom_loss": {
        "params": {
            "formula": "The training loss as an expression of pred and target (mse, l1, huber, cosine, ...).",
            "snr_gamma": "Min-SNR-gamma weighting (0: off). Weights each step by min(SNR, gamma) / (SNR + 1), so easy, "
                         "low-noise steps stop dominating; 5 is the usual value. It also lowers the loss value shown.",
        },
        "options": {"objective": {
            "flow_matching": "The model predicts the velocity noise - data. Every supported model is trained this way.",
            "v_prediction": "Velocity of older diffusion models; the native trainer always uses flow matching.",
            "epsilon": "Noise prediction of older diffusion models; the native trainer always uses flow matching.",
        }},
    },
    "loss_mixer": {
        "options": {"strategy": {
            "weighted_sum": "Each loss times its weight, added. Predictable.",
            "gradnorm_auto": "Rescales the auxiliary losses so their gradients stay comparable to the main one.",
            "uncertainty_homoscedastic": "Learns a weight per loss (Kendall et al.): noisier losses get less weight.",
        }},
    },
    "perceptual_loss": {
        "options": {
            "backbone": {
                "DINOv3-ViT-L/16": "Meta's DINOv3, large: strong on identity, shape and semantics. Gated on Hugging Face.",
                "DINOv3-ViT-B/16": "DINOv3 base: lighter and faster.",
                "DINOv2-ViT-L/14": "DINOv2, open: semantics and structure.",
                "LPIPS (Alex/VGG)": "Classic perceptual distance: texture and local detail.",
                "SigLIP-SO400M": "Image-text model: overall content and style.",
                "DreamSim": "Human-aligned similarity.",
                "FFT High-Frequency": "Compares the high frequencies of the spectrum: sharpness. No network.",
            },
            "feature_layers": {"final_cls": "Only the global summary token: overall content.",
                               "patch_tokens": "Every patch: spatial detail.",
                               "multi_scale": "Several depths: both."},
            "distance_metric": {"cosine": "Direction of the features (ignores their size).",
                                "l2_mse": "Squared difference.",
                                "smooth_l1": "Squared for small differences, linear for large ones (robust)."},
        },
    },
    "facial_pose_loss": {
        "options": {
            "detector": {
                "mediapipe_facemesh": "468 face landmarks and expression blendshapes.",
                "mediapipe_pose": "Body pose landmarks.",
                "dwpose_wholebody": "Whole body, hands and face keypoints.",
                "arcface_identity": "Face identity embedding.",
                "mediapipe_hands": "Hand landmarks.",
            },
            "focus_regions": {"full_face_468": "Every landmark.",
                              "eyes_mouth_brows": "The expressive parts.",
                              "lips_and_jaw": "Speech and jaw line.",
                              "eyes_gaze_only": "Eyes and gaze direction."},
        },
    },
    "rl_objective": {
        "params": {
            "reward_weight": "Weight of the reinforcement term next to the ordinary loss.",
            "kl_beta": "Keeps the model close to where it started; higher is more conservative.",
            "group_size": "Pictures generated per prompt and compared with each other (GRPO). More is steadier and slower.",
        },
        "options": {"algorithm": {
            "GRPO": "Flow-GRPO: several samples per prompt, each pushed by how much better it scored than the group.",
            "DPO": "Direct preference optimisation from preferred / rejected pairs.",
            "ReFL": "Back-propagates a differentiable reward through the last steps.",
            "DDPO": "Policy gradient over the whole denoising chain.",
        }},
    },
}

for _schedule in ("perceptual_loss", "facial_pose_loss"):
    HELP[_schedule]["options"]["weight_schedule"] = {
        "constant": "The same weight from Start Step on.",
        "linear_warmup": "Grows from zero to its weight over a tenth of the run, from Start Step.",
        "cosine_decay": "Starts at its weight and fades to zero by the end of the run.",
        "step_gate": "Off until Start Step, then full weight.",
    }

#: what each list setting decides (its choices are explained in HELP)
LIST_SETTINGS = {
    "rl_objective": {
        "algorithm": "Reinforcement learning method."
    },
    "custom_loss": {
        "objective": "What the model is trained to predict."
    },
    "optimizer": {
        "optimizer_type": "The update rule."
    },
    "lr_scheduler": {
        "schedule_type": "Shape of the learning rate over the run."
    },
}
