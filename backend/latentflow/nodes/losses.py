from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType


@register_node
class PerceptualVisionLossNode(BaseNode):
    spec = NodeSpec(
        type="perceptual_loss",
        title="Perceptual / DINOv3 Loss",
        category="Training",
        icon="eye",
        accent="#f43f5e",
        description="Computes semantic, structural, or high-frequency perceptual loss using DINOv3, DINOv2, LPIPS, SigLIP, DreamSim, or FFT spectrum matching.",
        inputs=[
            PortSpec(id="prediction", label="Model Pred", port_type=PortType.PREDICTION),
            PortSpec(id="target_latent", label="Target Latent", port_type=PortType.LATENT),
        ],
        outputs=[
            PortSpec(id="loss", label="Perceptual Loss", port_type=PortType.LOSS),
        ],
        params=[
            ParamSpec(
                name="backbone",
                label="Vision Backbone",
                kind="select",
                default="DINOv3-ViT-L/16",
                options=[
                    "DINOv3-ViT-L/16",
                    "DINOv3-ViT-B/16",
                    "DINOv2-ViT-L/14",
                    "LPIPS (Alex/VGG)",
                    "SigLIP-SO400M",
                    "DreamSim",
                    "FFT High-Frequency",
                ],
                description="Feature extractor used to compare predicted vs target image semantics, structure, or texture detail.",
            ),
            ParamSpec(
                name="feature_layers",
                label="Feature Layers",
                kind="select",
                default="multi_scale",
                options=["final_cls", "patch_tokens", "multi_scale"],
                visible_when={"backbone": ["DINOv3-ViT-L/16", "DINOv3-ViT-B/16", "DINOv2-ViT-L/14"]},
                description="Which transformer layers to align: CLS token (global semantics), patch tokens (spatial layout), or multi-scale.",
            ),
            ParamSpec(
                name="distance_metric",
                label="Distance Metric",
                kind="select",
                default="cosine",
                options=["cosine", "l2_mse", "smooth_l1"],
                description="Distance function between extracted feature maps of prediction and target.",
            ),
            ParamSpec(
                name="decode_to_rgb",
                label="Decode Latent via VAE",
                kind="boolean",
                default=True,
                description="Decodes predicted x0 latent back to RGB before passing into DINOv3/LPIPS (required for pixel-space vision backbones).",
            ),
            ParamSpec(
                name="max_timestep",
                label="Max Timestep (t <=)",
                kind="number",
                default=0.5,
                min=0.05,
                max=1.0,
                step=0.05,
                description="Only apply perceptual loss on cleaner timesteps (t <= max_timestep) where x0 reconstruction is sharp.",
            ),
            ParamSpec(
                name="weight_schedule",
                label="Dynamic Weight Schedule",
                kind="select",
                default="linear_warmup",
                options=["constant", "linear_warmup", "cosine_decay", "step_gate"],
                description="Controls how this loss's weight evolves over training steps (e.g. warmup gently or activate only in late refinement steps).",
            ),
            ParamSpec(
                name="loss_weight",
                label="Target Weight",
                kind="number",
                default=0.25,
                min=0.0,
                max=5.0,
                step=0.05,
                description="Peak multiplier for this perceptual loss term.",
            ),
            ParamSpec(
                name="start_step",
                label="Active From Step",
                kind="integer",
                default=0,
                min=0,
                max=100000,
                visible_when={"weight_schedule": ["step_gate", "linear_warmup"]},
                description="Step index when this loss begins contributing to gradients.",
            ),
            ParamSpec(
                name="end_step",
                label="Active Until Step (0=end)",
                kind="integer",
                default=0,
                min=0,
                max=100000,
                visible_when={"weight_schedule": ["step_gate"]},
                description="Optional step to turn off this loss (0 keeps it active until the end).",
            ),
        ],
    )


@register_node
class FacialPoseLossNode(BaseNode):
    spec = NodeSpec(
        type="facial_pose_loss",
        title="Face / Pose / Hand Loss",
        category="Training",
        icon="scanface",
        accent="#e879f9",
        description="Domain-specific structural loss using MediaPipe FaceMesh (expressions), DWPose/MediaPipe Pose (body posture), ArcFace (identity), or MediaPipe Hands.",
        inputs=[
            PortSpec(id="prediction", label="Model Pred", port_type=PortType.PREDICTION),
            PortSpec(id="target_latent", label="Target Latent", port_type=PortType.LATENT),
        ],
        outputs=[
            PortSpec(id="loss", label="Anatomy Loss", port_type=PortType.LOSS),
        ],
        params=[
            ParamSpec(
                name="detector",
                label="Alignment Detector",
                kind="select",
                default="mediapipe_facemesh",
                options=[
                    "mediapipe_facemesh",
                    "mediapipe_pose",
                    "dwpose_wholebody",
                    "arcface_identity",
                    "mediapipe_hands",
                ],
                description="Specialized detector used to penalize facial expression drift, pose errors, identity loss, or malformed hands.",
            ),
            ParamSpec(
                name="expression_blendshapes",
                label="Align Expression Blendshapes",
                kind="boolean",
                default=True,
                visible_when={"detector": ["mediapipe_facemesh"]},
                description="Uses MediaPipe's 52 facial expression blendshapes (smile, brow raise, eye blink) in addition to 468 3D landmarks.",
            ),
            ParamSpec(
                name="focus_regions",
                label="Facial Focus Regions",
                kind="select",
                default="eyes_mouth_brows",
                options=["full_face_468", "eyes_mouth_brows", "lips_and_jaw", "eyes_gaze_only"],
                visible_when={"detector": ["mediapipe_facemesh"]},
                description="Emphasizes key expressive landmarks (eyes, eyebrows, mouth) for stronger expression fidelity.",
            ),
            ParamSpec(
                name="skeleton_confidence",
                label="Min Keypoint Confidence",
                kind="number",
                default=0.45,
                min=0.1,
                max=0.95,
                step=0.05,
                visible_when={"detector": ["mediapipe_pose", "dwpose_wholebody", "mediapipe_hands"]},
                description="Ignores occluded or low-confidence keypoints below this threshold during loss computation.",
            ),
            ParamSpec(
                name="identity_margin",
                label="ArcFace Cosine Margin",
                kind="number",
                default=0.2,
                min=0.0,
                max=0.8,
                step=0.05,
                visible_when={"detector": ["arcface_identity"]},
                description="Minimum cosine similarity margin enforced between generated and target face embeddings.",
            ),
            ParamSpec(
                name="apply_every_n_steps",
                label="Compute Every N Steps",
                kind="integer",
                default=2,
                min=1,
                max=50,
                description="Amortizes detector overhead by computing auxiliary anatomy loss every N steps.",
            ),
            ParamSpec(
                name="weight_schedule",
                label="Dynamic Weight Schedule",
                kind="select",
                default="linear_warmup",
                options=["constant", "linear_warmup", "cosine_decay", "step_gate"],
                description="Dynamically schedules this anatomy/expression loss weight across training.",
            ),
            ParamSpec(
                name="loss_weight",
                label="Target Weight",
                kind="number",
                default=0.2,
                min=0.0,
                max=5.0,
                step=0.05,
                description="Peak weight for facial/pose alignment loss.",
            ),
            ParamSpec(
                name="start_step",
                label="Active From Step",
                kind="integer",
                default=10,
                min=0,
                max=100000,
                visible_when={"weight_schedule": ["step_gate", "linear_warmup"]},
                description="Delay anatomy loss until the model forms basic structure.",
            ),
        ],
    )


@register_node
class LossMixerNode(BaseNode):
    spec = NodeSpec(
        type="loss_mixer",
        title="Loss Mixer / Combiner",
        category="Training",
        icon="gitmerge",
        accent="#fb7185",
        description="Combines up to 4 independent LOSS streams (e.g. Flow Matching + DINOv3 + MediaPipe FaceMesh + GRPO RL) with manual weights or GradNorm auto-balancing.",
        inputs=[
            PortSpec(id="loss_1", label="Loss A (Primary)", port_type=PortType.LOSS),
            PortSpec(id="loss_2", label="Loss B (Aux)", port_type=PortType.LOSS, required=False),
            PortSpec(id="loss_3", label="Loss C (Aux)", port_type=PortType.LOSS, required=False),
            PortSpec(id="loss_4", label="Loss D (Aux)", port_type=PortType.LOSS, required=False),
        ],
        outputs=[
            PortSpec(id="loss", label="Combined Loss", port_type=PortType.LOSS),
        ],
        params=[
            ParamSpec(
                name="strategy",
                label="Combining Strategy",
                kind="select",
                default="weighted_sum",
                options=["weighted_sum", "gradnorm_auto", "uncertainty_homoscedastic"],
                description="weighted_sum uses fixed multipliers; gradnorm_auto & uncertainty dynamically balance gradient magnitudes across losses.",
            ),
            ParamSpec(
                name="weight_1",
                label="Weight A",
                kind="number",
                default=1.0,
                min=0.0,
                max=10.0,
                step=0.05,
                description="Multiplier applied to Loss A (typically primary Flow Matching / Diffusion loss).",
            ),
            ParamSpec(
                name="weight_2",
                label="Weight B",
                kind="number",
                default=0.25,
                min=0.0,
                max=10.0,
                step=0.05,
                description="Multiplier applied to Loss B (e.g. DINOv3 or LPIPS perceptual loss).",
            ),
            ParamSpec(
                name="weight_3",
                label="Weight C",
                kind="number",
                default=0.15,
                min=0.0,
                max=10.0,
                step=0.05,
                description="Multiplier applied to Loss C (e.g. MediaPipe FaceMesh or Pose loss).",
            ),
            ParamSpec(
                name="weight_4",
                label="Weight D",
                kind="number",
                default=0.1,
                min=0.0,
                max=10.0,
                step=0.05,
                description="Multiplier applied to Loss D (e.g. VLM RL Reward loss).",
            ),
            ParamSpec(
                name="aux_warmup_steps",
                label="Aux Loss Warmup Steps",
                kind="integer",
                default=100,
                min=0,
                max=5000,
                description="Ramps up auxiliary losses (B/C/D) linearly over N steps so early training stays stable.",
            ),
        ],
    )


@register_node
class MaskedLossNode(BaseNode):
    spec = NodeSpec(
        type="masked_loss",
        title="Masked Loss",
        category="Training",
        icon="scan",
        accent="#f97316",
        description="Trains only where the dataset's masks are white: the main loss of every latent pixel is weighted by "
                    "its mask, so the background, clothes or watermarks are not learned. The masks come from the Dataset "
                    "Loader (Loss Mask: mask folder or alpha channel).",
        inputs=[
            PortSpec(id="loss", label="Loss", port_type=PortType.LOSS),
        ],
        outputs=[
            PortSpec(id="loss", label="Masked Loss", port_type=PortType.LOSS),
        ],
        params=[
            ParamSpec(
                name="unmasked_weight",
                label="Weight Outside the Mask",
                kind="number",
                default=0.0,
                min=0.0,
                max=1.0,
                step=0.05,
                description="Loss weight of the black part: 0 ignores it, 0.1 still learns a little of it, 1 turns the mask off.",
            ),
            ParamSpec(
                name="unmasked_probability",
                label="Whole Picture Probability",
                kind="number",
                default=0.0,
                min=0.0,
                max=1.0,
                step=0.05,
                description="Share of the steps that train on the whole picture, without the mask (keeps the model "
                            "able to draw a coherent background).",
            ),
            ParamSpec(
                name="feather_px",
                label="Feather Edge (px)",
                kind="integer",
                default=0,
                min=0,
                max=64,
                description="Blurs the mask edge by this many pixels before it is reduced to the latent, so the border "
                            "between trained and ignored areas leaves no seam.",
            ),
            ParamSpec(
                name="invert",
                label="Invert Mask",
                kind="boolean",
                default=False,
                description="Trains the black part and ignores the white one.",
            ),
            ParamSpec(
                name="normalize_area",
                label="Normalize by Mask Area",
                kind="boolean",
                default=False,
                description="Divides the loss by the share of the picture the mask keeps, so a small mask trains as "
                            "strongly as the whole picture (off: a small mask gives a smaller loss).",
            ),
        ],
    )
