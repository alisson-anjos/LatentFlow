"""World model nodes: episode datasets for agents, probes of what a trained world model knows, and environments
an agent acts in (closed-loop tests, DAgger recording, reinforcement learning)."""

from __future__ import annotations

from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType

_ACCENT = "#14b8a6"


@register_node
class EpisodeDatasetNode(BaseNode):
    spec = NodeSpec(
        type="episode_dataset",
        title="Episode Dataset",
        category="Model Architect",
        icon="film",
        accent=_ACCENT,
        description="Load agent episodes (sensors, actions and anything else per step) from a folder of .safetensors "
                    "files recorded by a simulator, a game or a robot, split into train and validation by file. Feeds "
                    "Train Model From Scratch for a world model and World Model Probe.",
        outputs=[PortSpec(id="dataset", label="Episodes", port_type=PortType.DATASET)],
        params=[
            ParamSpec(name="folder", label="Episodes Folder", kind="string", default="./workspace/datasets/episodes",
                      placeholder="./workspace/datasets/my_agent_episodes"),
            ParamSpec(name="observations", label="Observation Keys (sensors)", kind="string", default="obs",
                      placeholder="lum, senses",
                      description="Tensors the agent perceives each step; they become the world model's sensors."),
            ParamSpec(name="action", label="Action Key", kind="string", default="action",
                      description="The action actually taken each step (conditions the prediction)."),
            ParamSpec(name="imitate", label="Imitation Target Key (optional)", kind="string", default="",
                      placeholder="teacher",
                      description="What a teacher would have done; the policy learns it (defaults to the action taken)."),
            ParamSpec(name="signal", label="Modulatory Signal Key (optional)", kind="string", default="",
                      description="A per-step scalar given to the plastic memory's dopamine (e.g. reward)."),
            ParamSpec(name="targets", label="Extra Target Keys (optional)", kind="string", default="",
                      description="Tensors for the model's extra taught heads (same names)."),
            ParamSpec(name="probes", label="Probe Keys (optional)", kind="string", default="",
                      description="Quantities never given to the model, only used to measure what it knows."),
            ParamSpec(name="layout", label="Tensor Layout", kind="select", default="time_batch", options=["time_batch", "time"],
                      description="time_batch: (T, B, …) parallel episodes per file; time: (T, …) one episode per file."),
            ParamSpec(name="val_fraction", label="Validation Fraction (by file)", kind="number", default=0.125, min=0.0, max=0.9, step=0.025),
            ParamSpec(name="max_files", label="Max Files (0 = all)", kind="integer", default=0, min=0, max=100000),
            ParamSpec(name="seed", label="Split Seed", kind="integer", default=0, min=0, max=2147483647),
        ],
    )


@register_node
class WorldModelProbeNode(BaseNode):
    spec = NodeSpec(
        type="world_model_probe",
        title="World Model Probe",
        category="Model Architect",
        icon="scan-search",
        accent=_ACCENT,
        description="Measure what a trained world model knows without training it: linear probes from its latent "
                    "(what it perceives) and its belief (what it remembers and expects) to probe quantities, "
                    "anticipation N steps ahead, and whether its surprise peaks when events happen.",
        inputs=[
            PortSpec(id="model", label="World Model", port_type=PortType.MODEL),
            PortSpec(id="dataset", label="Episodes", port_type=PortType.DATASET),
        ],
        outputs=[PortSpec(id="metrics", label="Probe Report", port_type=PortType.METRICS)],
        params=[
            ParamSpec(name="probe_keys", label="Probe Keys", kind="string", default="", placeholder="probe",
                      description="Dataset keys to read out (empty = the dataset's probe keys)."),
            ParamSpec(name="probe_names", label="Probe Value Names (optional)", kind="string", default="",
                      placeholder="person_cos, person_sin, person_dist",
                      description="Names for the values of the first probe key, for the chart."),
            ParamSpec(name="ahead_steps", label="Anticipation (steps ahead)", kind="integer", default=10, min=0, max=1000,
                      description="Also probe the belief at t for the value at t + N."),
            ParamSpec(name="event_key", label="Event Key (optional)", kind="string", default="",
                      description="A 0/1 per-step key; the report gives the AUROC of the model's surprise for it."),
            ParamSpec(name="windows", label="Windows", kind="integer", default=512, min=32, max=100000),
            ParamSpec(name="ridge", label="Ridge", kind="number", default=10.0, min=0.0, max=10000.0, step=1.0),
            ParamSpec(name="output_path", label="Save Chart", kind="string", default="./workspace/samples/world_model_probe.png"),
        ],
    )


@register_node
class EnvironmentNode(BaseNode):
    spec = NodeSpec(
        type="environment",
        title="Environment",
        category="Model Architect",
        icon="globe",
        accent=_ACCENT,
        description="Load a simulator, game or robot rig as a plugin class that agents act in: batched reset, "
                    "observe, step and an optional expert. Feeds Run in Environment and Train Policy in Environment. "
                    "The contract is in docs/MODEL_ARCHITECT.md (Environments).",
        outputs=[PortSpec(id="environment", label="Environment", port_type=PortType.ENVIRONMENT)],
        params=[
            ParamSpec(name="plugin", label="Plugin (file.py:Class or module:Class)", kind="string",
                      default="latentflow.environments.forage:ForageArena",
                      placeholder="./workspace/envs/my_env.py:MyEnv",
                      description="The environment class to load."),
            ParamSpec(name="options", label="Options (JSON)", kind="code", default="{}",
                      description="Keyword arguments given to the class, as a JSON object."),
            ParamSpec(name="batch", label="Parallel Agents", kind="integer", default=64, min=1, max=65536),
            ParamSpec(name="seed", label="Seed", kind="integer", default=0, min=0, max=2147483647),
            ParamSpec(name="device", label="Device", kind="select", default="cuda", options=["cuda", "cpu"]),
        ],
    )


@register_node
class EnvironmentRolloutNode(BaseNode):
    spec = NodeSpec(
        type="environment_rollout",
        title="Run in Environment",
        category="Model Architect",
        icon="gamepad-2",
        accent=_ACCENT,
        description="Let a world model (or the environment's expert, or a mix of both) act in an environment: "
                    "closed-loop scores, and optionally record the episodes for Episode Dataset. Recording rows "
                    "driven by the model with the expert's labels is DAgger: the model learns from its own mistakes.",
        inputs=[
            PortSpec(id="environment", label="Environment", port_type=PortType.ENVIRONMENT),
            PortSpec(id="model", label="World Model", port_type=PortType.MODEL, required=False),
        ],
        outputs=[PortSpec(id="metrics", label="Scores", port_type=PortType.METRICS)],
        params=[
            ParamSpec(name="driver", label="Who Acts", kind="select", default="model", options=["model", "expert", "mix"]),
            ParamSpec(name="model_share", label="Model Share (mix)", kind="number", default=0.5, min=0.0, max=1.0, step=0.05,
                      visible_when={"driver": ["mix"]}),
            ParamSpec(name="action_noise", label="Action Noise", kind="number", default=0.0, min=0.0, max=2.0, step=0.05),
            ParamSpec(name="episodes", label="Batches of Episodes", kind="integer", default=1, min=1, max=10000),
            ParamSpec(name="steps", label="Steps per Episode", kind="integer", default=600, min=1, max=1000000),
            ParamSpec(name="seed", label="First Seed", kind="integer", default=1000, min=0, max=2147483647),
            ParamSpec(name="record_folder", label="Record Episodes To (optional)", kind="string", default="",
                      placeholder="./workspace/datasets/dagger_round1",
                      description="Empty = only score; otherwise one .safetensors per batch, ready for Episode Dataset."),
        ],
    )


@register_node
class TrainPolicyInEnvironmentNode(BaseNode):
    training_steps_param = "iterations"
    spec = NodeSpec(
        type="train_policy_in_environment",
        title="Train Policy in Environment",
        category="Model Architect",
        icon="trophy",
        accent=_ACCENT,
        description="Reinforcement learning (PPO) of a world model's policy and reflex from the environment's "
                    "reward. The encoder and predictor stay frozen, so learning is fast; an optional imitation term "
                    "keeps the policy near the environment's expert while reward takes over.",
        inputs=[
            PortSpec(id="model", label="World Model", port_type=PortType.MODEL),
            PortSpec(id="environment", label="Environment", port_type=PortType.ENVIRONMENT),
        ],
        outputs=[
            PortSpec(id="model", label="Trained World Model", port_type=PortType.MODEL),
            PortSpec(id="metrics", label="Scores", port_type=PortType.METRICS),
        ],
        params=[
            ParamSpec(name="iterations", label="Iterations", kind="integer", default=200, min=1, max=1000000),
            ParamSpec(name="rollout_steps", label="Steps per Rollout", kind="integer", default=128, min=8, max=100000),
            ParamSpec(name="lr", label="Policy Learning Rate", kind="number", default=0.0001, min=0.0, max=0.1, step=0.00001),
            ParamSpec(name="value_lr", label="Value Learning Rate", kind="number", default=0.001, min=0.0, max=0.1, step=0.0001),
            ParamSpec(name="gamma", label="Discount (gamma)", kind="number", default=0.99, min=0.0, max=1.0, step=0.001),
            ParamSpec(name="gae_lambda", label="GAE Lambda", kind="number", default=0.95, min=0.0, max=1.0, step=0.01),
            ParamSpec(name="ppo_epochs", label="PPO Epochs", kind="integer", default=4, min=1, max=100),
            ParamSpec(name="minibatch", label="Minibatch", kind="integer", default=4096, min=32, max=1000000),
            ParamSpec(name="clip", label="PPO Clip", kind="number", default=0.2, min=0.01, max=1.0, step=0.01),
            ParamSpec(name="init_log_std", label="Exploration (initial log std)", kind="number", default=-1.0, min=-5.0, max=1.0, step=0.1),
            ParamSpec(name="entropy", label="Entropy Bonus", kind="number", default=0.0, min=0.0, max=1.0, step=0.001),
            ParamSpec(name="imitation_weight", label="Imitation of Expert", kind="number", default=0.0, min=0.0, max=10.0, step=0.05),
            ParamSpec(name="reward_scale", label="Reward Scale", kind="number", default=1.0, min=0.0, max=10000.0, step=0.1),
            ParamSpec(name="eval_every", label="Evaluate Every (iterations)", kind="integer", default=25, min=0, max=100000),
            ParamSpec(name="eval_steps", label="Evaluation Steps", kind="integer", default=600, min=10, max=1000000),
            ParamSpec(name="output_dir", label="Output Folder", kind="string", default="./workspace/models/policy_rl"),
            ParamSpec(name="resume", label="Resume", kind="select", default="no", options=["no", "last", "best"],
                      description="Continue a stopped run saved in the output folder."),
        ],
    )
