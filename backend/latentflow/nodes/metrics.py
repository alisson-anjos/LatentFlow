from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType


@register_node
class MetricsMonitorNode(BaseNode):
    spec = NodeSpec(
        type="metrics_monitor",
        title="Metrics & Tracking",
        category="Observability",
        icon="chart",
        accent="#2dd4bf",
        description="Tracks Loss, Grad Norm, PSNR, VRAM, and streams live metrics & sample images to Local UI, Weights & Biases (W&B), TensorBoard, or SwanLab.",
        inputs=[
            PortSpec(id="metrics", label="Telemetry Stream", port_type=PortType.METRICS),
        ],
        outputs=[],
        params=[
            ParamSpec(
                name="log_backend",
                label="Tracking Backend",
                kind="select",
                default="local_ui",
                options=["local_ui", "wandb", "tensorboard", "wandb_and_tensorboard", "swanlab"],
            ),
            ParamSpec(
                name="wandb_project",
                label="W&B Project",
                kind="string",
                default="latentflow-training",
                placeholder="my-diffusion-project",
                visible_when={"log_backend": ["wandb", "wandb_and_tensorboard"]},
            ),
            ParamSpec(
                name="wandb_entity",
                label="W&B Entity (Team/User)",
                kind="string",
                default="",
                placeholder="optional team or username",
                visible_when={"log_backend": ["wandb", "wandb_and_tensorboard"]},
            ),
            ParamSpec(
                name="wandb_run_name",
                label="Run Name",
                kind="string",
                default="h3-image-lora-run1",
                visible_when={"log_backend": ["wandb", "wandb_and_tensorboard", "swanlab"]},
            ),
            ParamSpec(
                name="log_images_to_tracker",
                label="Upload Sample Images",
                kind="boolean",
                default=True,
                visible_when={"log_backend": ["wandb", "tensorboard", "wandb_and_tensorboard", "swanlab"]},
            ),
            ParamSpec(
                name="tb_log_dir",
                label="TensorBoard Log Dir",
                kind="string",
                default="./workspace/runs/tensorboard",
                visible_when={"log_backend": ["tensorboard", "wandb_and_tensorboard"]},
            ),
            ParamSpec(
                name="track_psnr",
                label="Compute PSNR",
                kind="boolean",
                default=True,
            ),
            ParamSpec(
                name="track_grad_norm",
                label="Track Grad Norm",
                kind="boolean",
                default=True,
            ),
        ],
    )


@register_node
class ValidationSamplerNode(BaseNode):
    spec = NodeSpec(
        type="sample_generator",
        title="Validation Sampler",
        category="Observability",
        icon="camera",
        accent="#38bdf8",
        description="Generates periodic validation images or videos using fixed test prompts and seeds so you can track visual progress across training steps.",
        inputs=[
            PortSpec(id="model", label="Trainable Model", port_type=PortType.MODEL),
            PortSpec(id="vae_weights", label="VAE Weights", port_type=PortType.MODEL_FILE, required=False),
            PortSpec(id="conditioning", label="Prompt Cond", port_type=PortType.CONDITIONING, required=False),
            PortSpec(id="guide", label="Guide / Source Ref", port_type=PortType.GUIDE_BATCH, required=False),
            PortSpec(id="device", label="GPU Target", port_type=PortType.DEVICE, required=False),
        ],
        outputs=[
            PortSpec(id="media", label="Validation Samples", port_type=PortType.MEDIA_BATCH),
        ],
        params=[
            ParamSpec(
                name="inference_lora_path",
                label="Inference LoRA (.safetensors)",
                kind="string",
                default="",
                placeholder="./workspace/runs/.../lora.safetensors",
                description="Optional trained LoRA for Run Up To Here without a Trainer Engine. Blank uses the base model.",
            ),
            ParamSpec(
                name="inference_lora_strength",
                label="Inference LoRA Strength",
                kind="number",
                default=1.0,
                min=0.0,
                max=2.0,
                step=0.05,
                description="Multiplier for the selected LoRA at inference. Zero uses the base model.",
            ),
            ParamSpec(
                name="sample_attention_backend",
                label="Sample Attention",
                kind="select",
                default="auto",
                options=["auto", "sdpa_flash", "sdpa_efficient", "sdpa_math"],
                description="Select the PyTorch attention kernel for validation samples.",
            ),
            ParamSpec(
                name="sample_every_n_steps",
                label="Sample Every N Steps",
                kind="integer",
                default=10,
                min=1,
                max=5000,
                description="How often to pause briefly and run inference on your validation test prompts.",
            ),
            ParamSpec(
                name="test_prompts",
                label="Test Prompts (1 per line)",
                kind="code",
                default="a cinematic studio portrait of ohwx, soft rim lighting, 85mm lens\nohwx walking in neon rain at night, volumetric fog, ultra detailed",
                placeholder="Enter one validation prompt per line...",
                description="Each line is rendered as a validation sample so you can compare quality across checkpoints.",
            ),
            ParamSpec(
                name="control_input_paths",
                label="Guide / Input Images (1 per line)",
                kind="code",
                default="",
                placeholder="/path/to/sample1_source.png\n/path/to/sample2_source.png\n/path/to/sample3_source.png",
                description="Optional source/control image paths (1 per line, paired 1:1 with Test Prompts) for Edit / Guide Latent validation inference.",
            ),
            ParamSpec(
                name="save_samples_to_disk",
                label="Save Samples to Run Folder",
                kind="boolean",
                default=True,
                description="Saves each generated validation sample PNG/MP4 inside <output_dir>/samples/step_XXXX/.",
            ),
            ParamSpec(
                name="negative_prompt",
                label="Negative Prompt",
                kind="string",
                default="blurry, low quality, deformed, watermark",
                description="Optional negative guidance prompt (ignored on pure CFG-distilled models).",
            ),
            ParamSpec(
                name="inference_steps",
                label="Sampling Steps",
                kind="integer",
                default=6,
                min=1,
                max=50,
                description="Number of denoising steps for validation previews (6 steps for MiniMax-H3-Image, 20-28 for Flux/Qwen).",
            ),
            ParamSpec(
                name="cfg_scale",
                label="Guidance / CFG Scale",
                kind="number",
                default=3.5,
                min=1.0,
                max=15.0,
                step=0.5,
                description="Classifier-Free Guidance scale for prompt adherence during validation sampling.",
            ),
            ParamSpec(
                name="seed",
                label="Validation Seed",
                kind="integer",
                default=42,
                min=0,
                max=999999999,
                description="Random seed for reproducible side-by-side comparison across steps.",
            ),
            ParamSpec(
                name="fixed_seed",
                label="Keep Seed Fixed",
                kind="boolean",
                default=True,
                description="Uses the exact same initial noise every validation interval so you see pure learning progress.",
            ),
            ParamSpec(
                name="sample_resolution",
                label="Sample Resolution",
                kind="select",
                default="1024x1024",
                options=["512x512", "768x768", "1024x1024", "832x480 (Video)", "1280x720 (Video)", "custom"],
                description="Resolution of generated validation previews.",
            ),
            ParamSpec(
                name="custom_width",
                label="Custom Width (px)",
                kind="integer",
                default=1024,
                min=256,
                max=4096,
                step=32,
                visible_when={"sample_resolution": ["custom"]},
                description="Custom validation preview width in pixels.",
            ),
            ParamSpec(
                name="custom_height",
                label="Custom Height (px)",
                kind="integer",
                default=1024,
                min=256,
                max=4096,
                step=32,
                visible_when={"sample_resolution": ["custom"]},
                description="Custom validation preview height in pixels.",
            ),
            ParamSpec(
                name="sample_frames",
                label="Video Frames",
                kind="integer",
                default=0,
                min=0,
                max=257,
                description="Number of frames for video validation samples (0 uses the model default, e.g. 39 for MiniMax-H3 Video; ignored by image models).",
            ),
            ParamSpec(
                name="save_to_disk",
                label="Save Samples to Disk",
                kind="boolean",
                default=True,
                description="Saves PNG/MP4 validation strips into ./runs/<run_id>/samples/.",
            ),
        ],
    )


@register_node
class DataPreviewNode(BaseNode):
    spec = NodeSpec(
        type="data_preview",
        title="Data Preview / Probe",
        category="Observability",
        icon="eye",
        accent="#e2e8f0",
        description="Inspect any output item by item. Connect a second signal to Input B to compare it with Input A.",
        inputs=[
            PortSpec(id="data", label="Input A", port_type=PortType.ANY, required=False),
            PortSpec(id="comparison", label="Input B", port_type=PortType.ANY, required=False),
        ],
        outputs=[
            PortSpec(id="passthrough", label="Passthrough", port_type=PortType.ANY, required=False),
        ],
        params=[
            ParamSpec(
                name="display_mode",
                label="Display Mode",
                kind="select",
                default="auto_by_type",
                options=["auto_by_type", "tensor_stats", "text_console", "json_inspect"],
                description="auto_by_type automatically renders images for Media, tensor stats for Latents, text for Prompts, and JSON for Config/Models.",
            ),
            ParamSpec(
                name="update_every_n_steps",
                label="Refresh Every N Steps",
                kind="integer",
                default=1,
                min=1,
                max=100,
                description="How frequently to capture and display the live signal passing through this probe.",
            ),
            ParamSpec(
                name="show_shape_dtype",
                label="Show Tensor Shape & Dtype",
                kind="boolean",
                default=True,
                description="Displays tensor shape (e.g. [2, 24, 64, 64]), dtype (bf16), and min/max/mean/std statistics.",
            ),
        ],
    )



@register_node
class ImageSimilarityMetricsNode(BaseNode):
    spec = NodeSpec(
        type="image_metrics",
        title="Image Similarity & Quality",
        category="Observability",
        icon="activity",
        accent="#14b8a6",
        description="Compares two media streams (Reference vs Generated/Decoded) using PSNR, SSIM, MS-SSIM, LPIPS, DINOv3 Cosine, CLIP-Score, L1/RMSE, Color Delta-E, Sharpness, and FVD (Video). Can also export a differentiable metric loss.",
        inputs=[
            PortSpec(id="reference", label="Reference Media (A)", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="generated", label="Decoded / Gen Media (B)", port_type=PortType.MEDIA_BATCH),
        ],
        outputs=[
            PortSpec(id="metrics", label="Quality Report", port_type=PortType.METRICS),
            PortSpec(id="loss", label="Metric Loss (Opt)", port_type=PortType.LOSS),
        ],
        params=[
            ParamSpec(
                name="primary_metric",
                label="Primary Metric",
                kind="select",
                default="PSNR + SSIM + LPIPS",
                options=[
                    "PSNR + SSIM + LPIPS",
                    "PSNR (dB)",
                    "SSIM / MS-SSIM",
                    "LPIPS (Perceptual)",
                    "DINOv3 Cosine Similarity",
                    "CLIP Image-Image Score",
                    "Color Delta-E (LAB)",
                    "Sharpness (Laplacian)",
                    "FVD (Video Temporal)",
                ],
                description="Headline metric displayed on the node badge and tracked across steps.",
            ),
            ParamSpec(
                name="compute_psnr",
                label="Compute PSNR (dB)",
                kind="boolean",
                default=True,
                description="Peak Signal-to-Noise Ratio in decibels (higher is better; >30 dB is high fidelity VAE reconstruction).",
            ),
            ParamSpec(
                name="compute_ssim",
                label="Compute SSIM / MS-SSIM",
                kind="boolean",
                default=True,
                description="Structural Similarity Index (0.0 to 1.0, higher is better).",
            ),
            ParamSpec(
                name="compute_lpips",
                label="Compute LPIPS",
                kind="boolean",
                default=False,
                description="Learned Perceptual Image Patch Similarity (lower is better; 0.0 = identical).",
            ),
            ParamSpec(
                name="compute_dinov3_cosine",
                label="Compute DINOv3 Cosine",
                kind="boolean",
                default=False,
                description="Semantic feature cosine similarity via DINOv3 embeddings (0.0 to 1.0, higher preserves structure/identity).",
            ),
            ParamSpec(
                name="compute_color_delta_e",
                label="Compute Color Delta-E",
                kind="boolean",
                default=False,
                description="CIELAB perceptual color drift between Reference and Decoded output (lower = truer color).",
            ),
            ParamSpec(
                name="compute_sharpness",
                label="Compute Sharpness Ratio",
                kind="boolean",
                default=False,
                description="Laplacian high-frequency variance ratio to detect VAE blur or oversharpening.",
            ),
            ParamSpec(
                name="eval_every_n_steps",
                label="Evaluate Every N Steps",
                kind="integer",
                default=1,
                min=1,
                max=500,
                description="Frequency of computing similarity metrics.",
            ),
        ],
    )


@register_node
class TriggerAlertNode(BaseNode):
    spec = NodeSpec(
        type="trigger_alert",
        title="Trigger & Alert (Sound / Webhook)",
        category="Observability",
        icon="activity",
        accent="#f59e0b",
        description="Plays a browser sound alert and/or sends an HTTP POST webhook (Discord, Slack, n8n, custom API) when a training condition fires (loss threshold, checkpoint saved, completion, error).",
        inputs=[
            PortSpec(id="metrics", label="Telemetry Stream", port_type=PortType.METRICS),
        ],
        outputs=[],
        params=[
            ParamSpec(
                name="trigger_event",
                label="Trigger Condition",
                kind="select",
                default="loss_below",
                options=[
                    "loss_below",
                    "loss_above",
                    "grad_norm_spike",
                    "checkpoint_saved",
                    "training_completed",
                    "training_error",
                    "every_n_steps",
                ],
                description="Event or metric threshold that fires this alert.",
            ),
            ParamSpec(
                name="threshold",
                label="Threshold / N Steps",
                kind="number",
                default=0.25,
                min=0.0,
                max=100000.0,
                step=0.01,
                visible_when={"trigger_event": ["loss_below", "loss_above", "grad_norm_spike", "every_n_steps"]},
                description="Numeric threshold for loss_below, loss_above, grad_norm_spike, or step interval for every_n_steps.",
            ),
            ParamSpec(
                name="action_type",
                label="Action",
                kind="select",
                default="sound_chime",
                options=["sound_chime", "sound_beep", "sound_alarm", "webhook_post", "sound_and_webhook"],
                description="Play a browser sound via Web Audio API, POST JSON to a webhook URL, or both.",
            ),
            ParamSpec(
                name="webhook_url",
                label="Webhook URL (POST)",
                kind="string",
                default="",
                placeholder="https://discord.com/api/webhooks/... or https://your-api/hook",
                description="Endpoint that receives a JSON POST with {run_id, workflow_name, step, max_steps, loss, grad_norm, lr, checkpoint, content, text}.",
            ),
            ParamSpec(
                name="custom_message",
                label="Custom Message Template",
                kind="string",
                default="",
                placeholder="Run {run_id} hit step {step} with loss {loss} -> {checkpoint}",
                description="Optional message template supporting {run_id}, {workflow_name}, {step}, {max_steps}, {loss}, {grad_norm}, {lr}, {checkpoint}.",
            ),
            ParamSpec(
                name="repeat_mode",
                label="Repeat Mode",
                kind="select",
                default="once",
                options=["once", "max_n_times", "always"],
                description="Control how many times this alert can fire: Once (1x), Max N Times, or Always (with cooldown).",
            ),
            ParamSpec(
                name="max_fires",
                label="Max Fires (N)",
                kind="integer",
                default=3,
                min=1,
                max=1000,
                visible_when={"repeat_mode": ["max_n_times"]},
                description="Maximum number of times this alert will fire during a run.",
            ),
            ParamSpec(
                name="cooldown_steps",
                label="Cooldown (Steps)",
                kind="integer",
                default=25,
                min=0,
                max=5000,
                visible_when={"repeat_mode": ["max_n_times", "always"]},
                description="Minimum steps between repeated alerts.",
            ),
        ],
    )


@register_node
class CheckpointGrid(BaseNode):
    spec = NodeSpec(
        type="checkpoint_grid", title="Checkpoint Grid", category="Observability", icon="grid", accent="#22d3ee",
        description="Compare LoRA checkpoints across strengths and seeds, one grid per prompt and seed.",
        inputs=[p for p in ValidationSamplerNode.spec.inputs if p.id in {"model", "vae_weights", "guide"}],
        outputs=ValidationSamplerNode.spec.outputs,
        params=[
            ParamSpec(name="checkpoints", label="Checkpoints", kind="string", default="",
                      description="LoRA .safetensors paths separated by semicolons."),
            ParamSpec(name="strengths", label="Strengths", kind="string", default="0,0.5,1", editor="numbers", min=0, step=0.05,
                      suggestions=["0", "0.25", "0.5", "0.75", "1", "1.25"],
                      description="LoRA weights to compare. Zero shows the base model."),
            ParamSpec(name="seeds", label="Seeds", kind="string", default="42", editor="numbers", min=0, suggestions=["42", "43", "44", "45"],
                      description="Seeds to compare. Up to 64 samples in total."),
            *[p.model_copy(deep=True) for p in ValidationSamplerNode.spec.params if p.name in {
                "test_prompts", "control_input_paths", "negative_prompt", "inference_steps", "cfg_scale",
                "sample_resolution", "custom_width", "custom_height", "sample_attention_backend"}],
        ])
