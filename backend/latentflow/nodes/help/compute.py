"""Compute and observability nodes."""

HELP = {
    "gpu_device": {
        "params": {
            "vram_limit_gb": "Informational for the native trainer: its memory cap is the Trainer Engine's VRAM limit.",
            "tf32_enabled": "Lets matrix products use TF32 on Ampere and newer GPUs: faster, tiny precision loss. The native trainer reads it from the Kernel Accelerator.",
        },
        "options": {
            "execution_target": {"local_gpu": "This machine.",
                                 "runpod_cloud": "Label for a RunPod pod running this studio.",
                                 "vastai_cloud": "Label for a Vast.ai instance running this studio."},
            "gpu_ids": {"auto": "The first available GPU.", "cuda:0": "First GPU.", "cuda:1": "Second GPU.",
                        "cuda:0,1": "First two GPUs.", "cuda:0,1,2,3": "First four GPUs.", "all_gpus": "Every GPU.",
                        "cpu": "No GPU (only for tests; training is far too slow)."},
            "distributed_mode": {
                "single_gpu": "One GPU. Multi GPU training is set on the Trainer Engine (Multi-GPU Strategy).",
                "accelerate_ddp": "Not used by the native trainer; use the Trainer Engine's pytorch_data_parallel.",
                "fsdp2": "Not used by the native trainer; use the Trainer Engine's pytorch_block_parallel to split a model.",
                "deepspeed_zero2": "Not used by the native trainer.",
                "expert_parallel": "Not used by the native trainer.",
            },
        },
    },
    "kernel_accelerator": {
        "options": {
            "attention_backend": {
                "auto": "The fastest PyTorch kernel the GPU supports.",
                "sdpa_flash": "PyTorch's FlashAttention: fast and memory-light (needs fp16/bf16, Ampere or newer).",
                "sdpa_efficient": "PyTorch's memory-efficient attention: works more widely, a bit slower than flash.",
                "flash_attn_2": "The flash-attn package. Not wired into the native trainer: it falls back to PyTorch SDPA.",
                "flash_attn_3": "FlashAttention 3 (Hopper). Not wired into the native trainer: falls back to PyTorch SDPA.",
                "sage_attn": "SageAttention (8 bit). Inference only upstream; falls back to PyTorch SDPA in training.",
                "xformers": "xformers attention. Not wired into the native trainer: falls back to PyTorch SDPA.",
                "sdpa_math": "Plain matrix products: slow and memory hungry, but exact. For debugging.",
            },
            "compile_mode": {
                "default": "torch.compile with ordinary optimisations; quick to compile.",
                "reduce-overhead": "Also uses CUDA graphs: less launch overhead, more memory.",
                "max-autotune-no-cudagraphs": "Tries many kernel variants: long first compile, fastest steps.",
            },
        },
    },
    "metrics_monitor": {
        "params": {
            "wandb_project": "Weights & Biases project name.",
            "wandb_entity": "W&B team or user (blank: your default).",
            "wandb_run_name": "Name of the run in W&B.",
            "log_images_to_tracker": "Also uploads the sample pictures.",
            "tb_log_dir": "Folder of the TensorBoard event files.",
            "track_psnr": "Meant to add PSNR to the charts; not used by the native trainer yet.",
            "track_grad_norm": "Meant to toggle the gradient norm chart; the native trainer always records it.",
        },
        "options": {"log_backend": {
            "local_ui": "Only the studio's own charts.",
            "wandb": "Also Weights & Biases (key under Integrations).",
            "tensorboard": "Also TensorBoard event files.",
            "wandb_and_tensorboard": "Both.",
            "swanlab": "Not implemented yet: only the studio charts are written.",
        }},
    },
    "sample_generator": {
        "options": {
            "sample_attention_backend": {
                "auto": "Fastest PyTorch kernel.",
                "sdpa_flash": "PyTorch FlashAttention (falls back if the shapes are not supported).",
                "sdpa_efficient": "PyTorch memory-efficient attention.",
                "sdpa_math": "Exact and slow; same pictures as flash within rounding.",
            },
            "sample_resolution": {"512x512": "Fast previews.", "768x768": "Medium.", "1024x1024": "Full size for most image models.",
                                  "832x480 (Video)": "Small video.", "1280x720 (Video)": "720p video.",
                                  "custom": "Width and height of your choice."},
        },
    },
    "image_metrics": {
        "options": {"primary_metric": {
            "PSNR + SSIM + LPIPS": "Computes PSNR, SSIM and sharpness today (no LPIPS yet).",
            "PSNR (dB)": "Pixel error in decibels; higher is closer.",
            "SSIM / MS-SSIM": "Structural similarity, 1 is identical.",
            "LPIPS (Perceptual)": "Not computed yet: PSNR and SSIM are reported.",
            "DINOv3 Cosine Similarity": "Not computed yet: PSNR and SSIM are reported.",
            "CLIP Image-Image Score": "Not computed yet: PSNR and SSIM are reported.",
            "Color Delta-E (LAB)": "Not computed yet: PSNR and SSIM are reported.",
            "Sharpness (Laplacian)": "Variance of the Laplacian: higher is sharper.",
            "FVD (Video Temporal)": "Not computed yet: PSNR and SSIM are reported.",
        }},
    },
    "data_preview": {
        "options": {"display_mode": {"auto_by_type": "Pictures as pictures, text as text, tensors as statistics.",
                                     "tensor_stats": "Shape, mean, spread and range of tensors.",
                                     "text_console": "Everything as text.",
                                     "json_inspect": "The raw value as JSON."}},
    },
    "trigger_alert": {
        "options": {
            "trigger_event": {"loss_below": "Fires when the loss drops below the threshold.",
                              "loss_above": "Fires when the loss rises above the threshold.",
                              "grad_norm_spike": "Fires when the gradient norm exceeds the threshold.",
                              "checkpoint_saved": "After each saved checkpoint.",
                              "training_completed": "When the run ends normally.",
                              "training_error": "When the run fails.",
                              "every_n_steps": "Every N steps."},
            "action_type": {"sound_chime": "A soft sound in the browser.", "sound_beep": "A short beep.",
                            "sound_alarm": "A loud alarm.", "webhook_post": "POST to your URL (Discord, Slack, n8n...).",
                            "sound_and_webhook": "Both."},
            "repeat_mode": {"once": "Only the first time.", "max_n_times": "Up to N times.", "always": "Every time it happens."},
        },
    },
    "checkpoint_sync": {
        "params": {
            "hf_token": "Token with write access (blank: the one under Integrations).",
            "hf_path_prefix": "Subfolder inside the repository.",
            "s3_bucket_url": "s3://bucket/path for S3, R2 or B2.",
            "s3_endpoint_url": "Endpoint for R2, B2 or MinIO (blank for AWS).",
            "local_backup_dir": "Folder that receives copies.",
        },
        "options": {
            "provider": {"huggingface_hub": "Uploads to a Hugging Face model repository.",
                         "s3_r2_b2": "Uploads to S3-compatible storage.",
                         "local_copy": "Copies to another folder (a mounted drive, for example)."},
            "upload_trigger": {"every_checkpoint": "After each saved checkpoint.", "on_run_complete": "Only the final file.",
                               "both": "Each checkpoint and the final file."},
        },
    },
}

#: what each list setting decides (its choices are explained in HELP)
LIST_SETTINGS = {
    "gpu_device": {
        "execution_target": "Where this studio runs (a label for reports).",
        "gpu_ids": "GPUs this workflow may use.",
        "distributed_mode": "Older parallelism setting; the native trainer uses the Trainer Engine's strategy."
    },
    "kernel_accelerator": {
        "compile_mode": "How torch.compile optimises the model."
    },
    "metrics_monitor": {
        "log_backend": "Where metrics are sent besides the studio."
    }
}
