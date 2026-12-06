from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType


@register_node
class VLMCriticNode(BaseNode):
    spec = NodeSpec(
        type="vlm_critic",
        title="VLM / LLM Critic",
        category="AI Loop",
        icon="brain",
        accent="#ec4899",
        description="Uses a Local VLM (Qwen 3.5 9B / Ollama / vLLM) or API (OpenAI, Claude, Gemini) to score dataset samples, auto-caption, or act as an RL Reward Judge.",
        inputs=[
            PortSpec(id="media", label="Dataset Media", port_type=PortType.MEDIA_BATCH, required=False),
            PortSpec(id="text", label="Prompts", port_type=PortType.TEXT_BATCH, required=False),
            PortSpec(id="prediction", label="Generated Sample", port_type=PortType.PREDICTION, required=False),
            PortSpec(id="device", label="GPU Target", port_type=PortType.DEVICE, required=False),
        ],
        outputs=[
            PortSpec(id="media", label="Scored Media", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="text", label="Refined Captions", port_type=PortType.TEXT_BATCH),
            PortSpec(id="reward", label="Reward / Score", port_type=PortType.REWARD),
        ],
        params=[
            ParamSpec(
                name="role",
                label="Operating Mode",
                kind="select",
                default="auto_captioner",
                options=["dataset_curator", "rl_reward_judge", "auto_captioner"],
            ),
            ParamSpec(
                name="provider",
                label="VLM / LLM Provider",
                kind="select",
                default="local_native",
                options=[
                    "local_native",
                    "local_transformers",
                    "local_ollama",
                    "local_lmstudio",
                    "local_qwen35_9b",
                    "local_vllm",
                    "openai",
                    "anthropic_claude",
                    "google_gemini",
                ],
            ),
            ParamSpec(
                name="model_name",
                label="Model ID",
                kind="string",
                default="Qwen/Qwen3-VL-4B-Instruct",
                placeholder="qwen3.5:9b | Qwen/Qwen3.5-9B | gpt-4o | gemini-2.5-flash | claude-3-7-sonnet",
            ),
            ParamSpec(
                name="model_precision",
                label="Local Model Weights",
                kind="select",
                default="bf16",
                options=["bf16", "int8"],
                visible_when={"provider": ["local_native"]},
                description="int8 needs about half the GPU memory, for example when a judge shares the card with the model being trained.",
            ),
            ParamSpec(
                name="dynamic_vram",
                label="DynamicVRAM Offload",
                kind="select",
                default="auto",
                options=["auto", "full", "off"],
                visible_when={"provider": ["local_native"]},
                description="auto keeps as many layers on GPU as fit with 2 GB headroom and streams the rest; full streams every layer 1-by-1 (~0 MB idle VRAM, ideal for Flow-GRPO or large VLMs); off keeps the whole model on GPU.",
            ),
            ParamSpec(
                name="endpoint_url",
                label="API / Local Endpoint URL",
                kind="string",
                default="",
                placeholder="http://127.0.0.1:11434/v1/chat/completions (auto if blank)",
                description="Optional custom OpenAI-compatible / Ollama / LM Studio / vLLM endpoint URL. Leave blank for provider default.",
            ),
            ParamSpec(
                name="api_key",
                label="API Key (Optional / Env)",
                kind="string",
                default="",
                placeholder="Uses OPENAI_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY if blank",
                visible_when={"provider": ["openai", "anthropic_claude", "google_gemini", "local_vllm"]},
            ),
            ParamSpec(
                name="trigger_prefix",
                label="Trigger Word / Prefix",
                kind="string",
                default="",
                placeholder="e.g. ohwx woman, (optional prefix prepended to captions)",
                visible_when={"role": ["auto_captioner", "dataset_curator"]},
            ),
            ParamSpec(
                name="video_frames_to_sample",
                label="Video Frames to Sample",
                kind="integer",
                default=4,
                min=1,
                max=16,
                visible_when={"role": ["auto_captioner", "dataset_curator"]},
                description="Number of evenly spaced frames sampled from each video clip before sending to the VLM.",
            ),
            ParamSpec(
                name="rubric",
                label="Instruction / Prompt Template",
                kind="code",
                default="Score 0-10 on visual fidelity, anatomy, lighting coherence, and strict prompt adherence.",
            ),
            ParamSpec(
                name="eval_every",
                label="Judge Every N Steps",
                kind="integer",
                default=5,
                min=1,
                max=500,
                visible_when={"role": ["rl_reward_judge"]},
            ),
        ],
    )


@register_node
class RLObjectiveNode(BaseNode):
    spec = NodeSpec(
        type="rl_objective",
        title="RL Objective (GRPO/DPO)",
        category="AI Loop",
        icon="trophy",
        accent="#f43f5e",
        description="Converts VLM/LLM Reward signals into Reinforcement Learning policy gradients (GRPO, DPO, ReFL, DDPO).",
        inputs=[
            PortSpec(id="prediction", label="Model Pred", port_type=PortType.PREDICTION),
            PortSpec(id="reward", label="VLM Reward", port_type=PortType.REWARD),
        ],
        outputs=[
            PortSpec(id="loss", label="RL Policy Loss", port_type=PortType.LOSS),
        ],
        params=[
            ParamSpec(
                name="algorithm",
                label="RL Algorithm",
                kind="select",
                default="GRPO",
                options=["GRPO", "DPO", "ReFL", "DDPO"],
            ),
            ParamSpec(
                name="reward_weight",
                label="Reward Weight",
                kind="number",
                default=0.25,
                min=0.01,
                max=5.0,
                step=0.05,
            ),
            ParamSpec(
                name="kl_beta",
                label="KL Penalty (beta)",
                kind="number",
                default=0.04,
                min=0.0,
                max=1.0,
                step=0.01,
            ),
            ParamSpec(
                name="group_size",
                label="Rollout Group Size",
                kind="integer",
                default=4,
                min=2,
                max=16,
            ),
        ],
    )
