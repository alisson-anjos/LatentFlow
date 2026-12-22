"""Control-flow & dynamic curriculum nodes for LatentFlow training graphs."""

from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType


@register_node
class DatasetSwitchNode(BaseNode):
    spec = NodeSpec(
        type="dataset_switch",
        title="Dataset Switch (If)",
        category="Dataset",
        icon="git-branch",
        accent="#38bdf8",
        description="Routes training batches between Dataset A and Dataset B dynamically based on step, progress %, EMA loss, crossfade, or alternating cadence.",
        inputs=[
            PortSpec(id="media", label="Dataset A", port_type=PortType.MEDIA_BATCH, required=True),
            PortSpec(id="b", label="Dataset B", port_type=PortType.MEDIA_BATCH, required=True),
        ],
        outputs=[
            PortSpec(id="media", label="Routed Media", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="text", label="Routed Prompts", port_type=PortType.TEXT_BATCH, required=False),
            PortSpec(id="guide", label="Routed Guide", port_type=PortType.GUIDE_BATCH, required=False),
        ],
        params=[
            ParamSpec(
                name="mode",
                label="Routing Mode",
                kind="select",
                default="switch_at_condition",
                options=["switch_at_condition", "crossfade_a_to_b", "alternate_steps", "weighted_mix"],
            ),
            ParamSpec(
                name="condition",
                label="Condition",
                kind="select",
                default="step_gte",
                options=["step_gte", "progress_gte", "ema_loss_lte"],
                visible_when={"mode": ["switch_at_condition", "crossfade_a_to_b"]},
            ),
            ParamSpec(
                name="switch_step",
                label="Switch at Step",
                kind="integer",
                default=500,
                min=1,
                max=100000,
                visible_when={"mode": ["switch_at_condition", "crossfade_a_to_b"], "condition": ["step_gte"]},
            ),
            ParamSpec(
                name="switch_progress",
                label="Switch at Progress",
                kind="number",
                default=0.5,
                min=0.05,
                max=0.95,
                step=0.05,
                visible_when={"mode": ["switch_at_condition", "crossfade_a_to_b"], "condition": ["progress_gte"]},
            ),
            ParamSpec(
                name="loss_threshold",
                label="EMA Loss Threshold",
                kind="number",
                default=0.10,
                min=0.001,
                max=10.0,
                step=0.01,
                visible_when={"mode": ["switch_at_condition", "crossfade_a_to_b"], "condition": ["ema_loss_lte"]},
            ),
            ParamSpec(
                name="transition_steps",
                label="Crossfade Steps",
                kind="integer",
                default=100,
                min=0,
                max=10000,
                visible_when={"mode": ["crossfade_a_to_b"]},
            ),
            ParamSpec(
                name="latch_switch",
                label="Latch Once Triggered",
                kind="boolean",
                default=True,
                visible_when={"mode": ["switch_at_condition", "crossfade_a_to_b"], "condition": ["ema_loss_lte"]},
            ),
            ParamSpec(
                name="steps_a",
                label="Steps on A",
                kind="integer",
                default=4,
                min=1,
                max=1000,
                visible_when={"mode": ["alternate_steps"]},
            ),
            ParamSpec(
                name="steps_b",
                label="Steps on B",
                kind="integer",
                default=1,
                min=1,
                max=1000,
                visible_when={"mode": ["alternate_steps"]},
            ),
            ParamSpec(
                name="prob_b",
                label="Dataset B Probability",
                kind="number",
                default=0.5,
                min=0.0,
                max=1.0,
                step=0.05,
                visible_when={"mode": ["weighted_mix"]},
            ),
        ],
    )


@register_node
class NoiseScheduleSwitchNode(BaseNode):
    spec = NodeSpec(
        type="noise_schedule_switch",
        title="Noise Curriculum Switch (If)",
        category="Training",
        icon="git-branch",
        accent="#22d3ee",
        description="Switches or blends between two Noise & Timestep Schedulers during training (e.g. high-noise structure early, clean-end detail late).",
        inputs=[
            PortSpec(id="schedule_a", label="Schedule A (Early)", port_type=PortType.NOISE_SCHEDULE, required=True),
            PortSpec(id="schedule_b", label="Schedule B (Late)", port_type=PortType.NOISE_SCHEDULE, required=True),
        ],
        outputs=[
            PortSpec(id="schedule", label="Timestep Schedule", port_type=PortType.NOISE_SCHEDULE),
        ],
        params=[
            ParamSpec(
                name="condition",
                label="Condition",
                kind="select",
                default="progress_gte",
                options=["step_gte", "progress_gte", "ema_loss_lte"],
            ),
            ParamSpec(
                name="switch_step",
                label="Switch at Step",
                kind="integer",
                default=500,
                min=1,
                max=100000,
                visible_when={"condition": ["step_gte"]},
            ),
            ParamSpec(
                name="switch_progress",
                label="Switch at Progress",
                kind="number",
                default=0.5,
                min=0.05,
                max=0.95,
                step=0.05,
                visible_when={"condition": ["progress_gte"]},
            ),
            ParamSpec(
                name="loss_threshold",
                label="EMA Loss Threshold",
                kind="number",
                default=0.10,
                min=0.001,
                max=10.0,
                step=0.01,
                visible_when={"condition": ["ema_loss_lte"]},
            ),
            ParamSpec(
                name="transition_steps",
                label="Crossfade Steps",
                kind="integer",
                default=0,
                min=0,
                max=10000,
            ),
            ParamSpec(
                name="latch_switch",
                label="Latch Once Triggered",
                kind="boolean",
                default=True,
                visible_when={"condition": ["ema_loss_lte"]},
            ),
        ],
    )


@register_node
class LossGateNode(BaseNode):
    spec = NodeSpec(
        type="loss_gate",
        title="Conditional Loss Gate (If)",
        category="Training",
        icon="sliders",
        accent="#f87171",
        description="Gates or ramps auxiliary losses (skipping GPU decode when closed) or switches primary loss formulas based on step, progress %, or EMA loss.",
        inputs=[
            PortSpec(id="loss_true", label="Loss (When True)", port_type=PortType.LOSS, required=True),
            PortSpec(id="loss_false", label="Loss (When False / Opt.)", port_type=PortType.LOSS, required=False),
        ],
        outputs=[
            PortSpec(id="loss", label="Gated Loss", port_type=PortType.LOSS),
        ],
        params=[
            ParamSpec(
                name="condition",
                label="Condition",
                kind="select",
                default="ema_loss_lte",
                options=["step_gte", "progress_gte", "ema_loss_lte", "step_range", "every_n_steps"],
            ),
            ParamSpec(
                name="switch_step",
                label="Start / Switch Step",
                kind="integer",
                default=200,
                min=1,
                max=100000,
                visible_when={"condition": ["step_gte", "step_range"]},
            ),
            ParamSpec(
                name="end_step",
                label="End Step (0 = Run End)",
                kind="integer",
                default=0,
                min=0,
                max=100000,
                visible_when={"condition": ["step_range"]},
            ),
            ParamSpec(
                name="switch_progress",
                label="Switch at Progress",
                kind="number",
                default=0.3,
                min=0.05,
                max=0.95,
                step=0.05,
                visible_when={"condition": ["progress_gte"]},
            ),
            ParamSpec(
                name="loss_threshold",
                label="EMA Loss Threshold",
                kind="number",
                default=0.12,
                min=0.001,
                max=10.0,
                step=0.01,
                visible_when={"condition": ["ema_loss_lte"]},
            ),
            ParamSpec(
                name="every_n",
                label="Every N Steps",
                kind="integer",
                default=4,
                min=1,
                max=1000,
                visible_when={"condition": ["every_n_steps"]},
            ),
            ParamSpec(
                name="ramp_steps",
                label="Ramp-In Steps",
                kind="integer",
                default=50,
                min=0,
                max=5000,
            ),
            ParamSpec(
                name="weight_true",
                label="Weight (True Branch)",
                kind="number",
                default=1.0,
                min=0.0,
                max=10.0,
                step=0.05,
            ),
            ParamSpec(
                name="weight_false",
                label="Weight (False Branch)",
                kind="number",
                default=0.0,
                min=0.0,
                max=10.0,
                step=0.05,
            ),
            ParamSpec(
                name="latch",
                label="Latch Once Triggered",
                kind="boolean",
                default=True,
                visible_when={"condition": ["ema_loss_lte"]},
            ),
        ],
    )


@register_node
class TrainingGuardNode(BaseNode):
    spec = NodeSpec(
        type="training_guard",
        title="Training Guard (If / Auto-Stop)",
        category="Training",
        icon="shield",
        accent="#10b981",
        description="Monitors EMA loss and gradient norms to skip outlier spikes, save the best checkpoint automatically, decay LR on plateau, or early-stop.",
        inputs=[
            PortSpec(id="metrics", label="Telemetry Stream", port_type=PortType.METRICS, required=True),
        ],
        outputs=[],
        params=[
            ParamSpec(
                name="ema_alpha",
                label="EMA Smoothing (Alpha)",
                kind="number",
                default=0.1,
                min=0.01,
                max=0.5,
                step=0.01,
            ),
            ParamSpec(
                name="min_steps",
                label="Warmup Min Steps",
                kind="integer",
                default=50,
                min=0,
                max=100000,
            ),
            ParamSpec(
                name="save_best_checkpoint",
                label="Auto-Save Best Checkpoint",
                kind="boolean",
                default=True,
            ),
            ParamSpec(
                name="best_cooldown_steps",
                label="Best Save Cooldown Steps",
                kind="integer",
                default=25,
                min=1,
                max=5000,
                visible_when={"save_best_checkpoint": [True]},
            ),
            ParamSpec(
                name="early_stop_on_plateau",
                label="Early Stop on Plateau",
                kind="boolean",
                default=False,
            ),
            ParamSpec(
                name="patience_steps",
                label="Early Stop Patience",
                kind="integer",
                default=150,
                min=10,
                max=50000,
                visible_when={"early_stop_on_plateau": [True]},
            ),
            ParamSpec(
                name="min_delta",
                label="Min EMA Improvement",
                kind="number",
                default=0.001,
                min=0.0,
                max=1.0,
                step=0.0005,
                visible_when={"early_stop_on_plateau": [True]},
            ),
            ParamSpec(
                name="reduce_lr_on_plateau",
                label="Reduce LR on Plateau",
                kind="boolean",
                default=False,
            ),
            ParamSpec(
                name="lr_patience",
                label="LR Plateau Patience",
                kind="integer",
                default=80,
                min=10,
                max=50000,
                visible_when={"reduce_lr_on_plateau": [True]},
            ),
            ParamSpec(
                name="lr_decay_factor",
                label="LR Decay Factor",
                kind="number",
                default=0.5,
                min=0.1,
                max=0.95,
                step=0.05,
                visible_when={"reduce_lr_on_plateau": [True]},
            ),
            ParamSpec(
                name="skip_grad_spike",
                label="Skip Gradient Spikes",
                kind="boolean",
                default=True,
            ),
            ParamSpec(
                name="max_grad_spike",
                label="Max Grad Norm Before Skip",
                kind="number",
                default=10.0,
                min=1.0,
                max=1000.0,
                step=1.0,
                visible_when={"skip_grad_spike": [True]},
            ),
        ],
    )


@register_node
class ValidationEvaluator(BaseNode):
    spec = NodeSpec(
        type="validation_evaluator", title="Validation Evaluator", category="Training",
        icon="chart-line", accent="#22d3ee",
        description="Measure held-out velocity MSE with fixed noise. Connect the output to Training Guard.",
        inputs=[PortSpec(id="validation", label="Validation", port_type=PortType.MEDIA_BATCH),
                PortSpec(id="metrics", label="Telemetry Stream", port_type=PortType.METRICS)],
        outputs=[PortSpec(id="metrics", label="Telemetry Stream", port_type=PortType.METRICS)],
        params=[ParamSpec(name="interval", label="Validate Every (Steps)", kind="integer", default=100, min=1),
                ParamSpec(name="limit", label="Validation samples", kind="integer", default=8, min=1, max=1024)],
    )


@register_node
class PriorPreservation(BaseNode):
    spec = NodeSpec(
        type="prior_preservation", title="Prior Preservation", category="Training",
        icon="shield", accent="#22d3ee",
        description="Penalize deviation from the frozen base model on the same noisy input.",
        inputs=[PortSpec(id="metrics", label="Telemetry Stream", port_type=PortType.METRICS)],
        outputs=[],
        params=[ParamSpec(name="weight", label="Preservation weight", kind="number",
                          default=.1, min=0, max=10, step=.01)],
    )


@register_node
class DistillFromBase(BaseNode):
    spec = NodeSpec(
        type="base_distillation", title="Distill from Base", category="Training",
        icon="graduation-cap", accent="#a78bfa",
        description="Teaches the trained model to give the frozen base model's prediction on the same noisy input: the "
                    "base runs without the adapter and in its own layout (for example without a Patch Plan).",
        inputs=[PortSpec(id="metrics", label="Telemetry Stream", port_type=PortType.METRICS)],
        outputs=[],
        params=[ParamSpec(name="weight", label="Distill weight", kind="number", default=1.0, min=0, max=10, step=.01,
                          description="Multiplier of the MSE between the trained model's and the base model's predictions."),
                ParamSpec(name="data_weight", label="Data loss weight", kind="number", default=0.0, min=0, max=10, step=.01,
                          description="Multiplier of the usual loss against the dataset. 0 learns only from the base model, "
                                      "so captions and clips only need to look like what the model will generate.")],
    )
