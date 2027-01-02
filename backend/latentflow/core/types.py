from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field

from latentflow.core.port_help import PORT_TYPE_HELP


class PortType(str, Enum):
    """Typed ports that govern valid connections across the training graph."""

    DATASET = "DATASET"
    MEDIA_BATCH = "MEDIA_BATCH"      # Image / Video tensor batch
    TEXT_BATCH = "TEXT_BATCH"        # Captions / prompts
    GUIDE_BATCH = "GUIDE_BATCH"      # ControlNet / depth / pose / mask / edit ref
    LATENT = "LATENT"                # Encoded VAE latent tensor
    CONDITIONING = "CONDITIONING"    # Encoded text embeddings
    MODEL = "MODEL"                  # Backbone DiT / Unified MoE
    ARCHITECTURE = "ARCHITECTURE"    # Modular from-scratch architecture blueprint
    LORA = "LORA"                    # Trainable adapter weights
    TOKENIZER = "TOKENIZER"
    REWARD_MODEL = "REWARD_MODEL"
    PATCH_PLAN = "PATCH_PLAN"        # Token size of the generated video per noise level (Patch Plan)
    MERGED_MIDDLE = "MERGED_MIDDLE"  # Which blocks of the model work on merged tokens (Merged Middle)
    SPATIAL_KEY = "SPATIAL_KEY"      # Restores the detail lost in merged tokens (Spatial Plato's Key)
    PREDICTION = "PREDICTION"        # Model velocity / noise / x0 prediction
    REWARD = "REWARD"                # VLM / LLM scalar reward signal for RL
    LOSS = "LOSS"                    # Scalar loss function / value
    OPTIMIZER = "OPTIMIZER"          # Optimizer configuration/state
    SCHEDULER = "SCHEDULER"          # LR scheduler
    NOISE_SCHEDULE = "NOISE_SCHEDULE"  # Diffusion / Flow-Matching timestep & noise schedule
    DEVICE = "DEVICE"                # GPU / Multi-GPU compute placement
    MODEL_FILE = "MODEL_FILE"        # A model file on disk, or the pending conversion of one
    METRICS = "METRICS"              # Training telemetry stream
    ENVIRONMENT = "ENVIRONMENT"      # A simulator / game / robot plugin an agent acts in
    TENSOR = "TENSOR"                # Generic feature/data tensor (Latent/Cond/Pred/Media/Guide only)
    ANY = "ANY"                      # Wildcard port (Reroute / Data Preview / Save to Disk only)


PORT_COLORS: dict[PortType, str] = {
    PortType.DATASET: "#38bdf8",       # sky
    PortType.MEDIA_BATCH: "#22d3ee",   # cyan
    PortType.TEXT_BATCH: "#a78bfa",    # violet
    PortType.GUIDE_BATCH: "#f472b6",   # pink
    PortType.LATENT: "#818cf8",        # indigo
    PortType.CONDITIONING: "#c084fc",  # purple
    PortType.MODEL_FILE: "#14b8a6",
    PortType.MODEL: "#fb923c",         # orange
    PortType.ARCHITECTURE: "#ec4899",  # pink-500 blueprint
    PortType.LORA: "#facc15",          # yellow
    PortType.TOKENIZER: "#38bdf8",
    PortType.REWARD_MODEL: "#c084fc",
    PortType.PATCH_PLAN: "#f59e0b",    # amber-500
    PortType.MERGED_MIDDLE: "#e879f9",  # fuchsia-400
    PortType.SPATIAL_KEY: "#fcd34d",   # amber-300 key
    PortType.PREDICTION: "#34d399",    # emerald
    PortType.REWARD: "#f43f5e",        # rose
    PortType.LOSS: "#f87171",          # red
    PortType.OPTIMIZER: "#fbbf24",     # amber
    PortType.SCHEDULER: "#a3e635",     # lime
    PortType.NOISE_SCHEDULE: "#22d3ee",  # cyan
    PortType.DEVICE: "#10b981",        # emerald-500
    PortType.METRICS: "#2dd4bf",       # teal
    PortType.ENVIRONMENT: "#84cc16",   # lime-500 world
    PortType.TENSOR: "#60a5fa",        # blue-400 tensor
    PortType.ANY: "#e2e8f0",           # slate-200 wildcard
}

TENSOR_PORT_TYPES: set[PortType] = {
    PortType.TENSOR,
    PortType.LATENT,
    PortType.CONDITIONING,
    PortType.PREDICTION,
    PortType.MEDIA_BATCH,
    PortType.GUIDE_BATCH,
}


class PortSpec(BaseModel):
    id: str
    label: str
    port_type: PortType
    required: bool = True
    color: str = ""
    #: what flows through this port and what to connect to it (tooltip); its type explains it when empty
    description: str = ""

    def model_post_init(self, __context: Any) -> None:
        if not self.color:
            self.color = PORT_COLORS.get(self.port_type, "#94a3b8")
        if not self.description:
            self.description = PORT_TYPE_HELP.get(self.port_type.value, "")


class ParamSpec(BaseModel):
    name: str
    label: str
    kind: Literal["string", "number", "integer", "boolean", "select", "code", "mapping"]
    default: Any = None
    options: list[str] | None = None
    #: option -> what choosing it does (documentation and tooltips)
    option_help: dict[str, str] | None = None
    #: option -> model family, lets the UI filter long preset lists
    option_groups: dict[str, str] | None = None
    #: draws a text value as a list to pick from or fill in; the value itself stays text
    editor: Literal["", "clips", "numbers", "ranges", "words", "levels", "weights"] = ""
    #: values that the editor offers; others are allowed too
    suggestions: list[str] | None = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    placeholder: str | None = None
    description: str | None = None
    visible_when: dict[str, list[Any]] | None = None
    group: str = "General"


class NodeSpec(BaseModel):
    type: str
    title: str
    category: Literal["Data", "Image · Dimension", "Image · Adjust", "Image · Filter", "Image · Channels",
                      "Image · Compose", "Dataset", "Captions", "AI Loop", "Encoders", "Models", "Model Architect", "Model Tools", "Compute", "Training", "Observability"]
    icon: str
    accent: str
    description: str
    inputs: list[PortSpec] = Field(default_factory=list)
    outputs: list[PortSpec] = Field(default_factory=list)
    params: list[ParamSpec] = Field(default_factory=list)
    adds: Literal["", "guide", "reference"] = ""  # what this node attaches to every item of the stream


class GraphNode(BaseModel):
    id: str
    type: str
    position: dict[str, float] = Field(default_factory=lambda: {"x": 0.0, "y": 0.0})
    params: dict[str, Any] = Field(default_factory=dict)
    bypassed: bool = False


class GraphEdge(BaseModel):
    id: str
    source: str
    source_handle: str
    target: str
    target_handle: str


class GraphPayload(BaseModel):
    name: str = "Untitled Workflow"
    tab_id: str = "tab_default"
    target_node_id: str | None = None
    modality: Literal["image", "video", "mixed", "text", "vlm_image_text"] = "image"
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class ValidationIssue(BaseModel):
    level: Literal["error", "warning"]
    message: str
    code: str | None = None  # lets the interface translate the message
    args: dict[str, str] = Field(default_factory=dict)
    node_id: str | None = None
    edge_id: str | None = None


class ValidationResult(BaseModel):
    valid: bool
    execution_order: list[str] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)


class CompiledPlan(BaseModel):
    workflow_name: str
    modality: Literal["image", "video", "mixed", "text", "vlm_image_text"]
    execution_order: list[str]
    nodes_by_id: dict[str, GraphNode]
    edges: list[GraphEdge]
    summary: dict[str, Any] = Field(default_factory=dict)
