"""Few-step distillation: prompts, encoded prompts, sizes of the clips and the DMD2 method itself."""

from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType

CLIPS = "448x256 3.3s 12.5fps 2\n640x352 3.3s 12.5fps 1"


@register_node
class PromptSetNode(BaseNode):
    spec = NodeSpec(
        type="prompt_set", title="Prompt Set", category="Data", icon="list", accent="#a78bfa",
        description="Prompts for a training that needs no pictures or videos, such as DMD2 Distillation. Type them here, or "
                    "point to a .txt file, a .jsonl file or a folder with one prompt per .txt file.",
        inputs=[],
        outputs=[PortSpec(id="text", label="Prompts", port_type=PortType.TEXT_BATCH)],
        params=[
            ParamSpec(name="source", label="Prompts From", kind="select", default="text", options=["text", "file_or_folder"],
                      option_help={"text": "The prompts typed in this node.",
                                   "file_or_folder": "A .txt or .jsonl file, or a folder with one prompt per .txt file."},
                      description="Where the prompts come from."),
            ParamSpec(name="prompts", label="Prompts", kind="code", default="", visible_when={"source": ["text"]},
                      placeholder="A red fox runs through snow, close-up. Sound of paws on snow.",
                      description="The prompts, separated as Prompt Layout says. Hundreds of different prompts work best."),
            ParamSpec(name="path", label="File or Folder", kind="string", default="", visible_when={"source": ["file_or_folder"]},
                      placeholder="./workspace/datasets/prompts.txt",
                      description="A .txt file, a .jsonl file with a 'prompt', 'text' or 'caption' in every line, or a folder of .txt files."),
            ParamSpec(name="layout", label="Prompt Layout", kind="select", default="one_per_line",
                      options=["one_per_line", "blank_line_between"],
                      option_help={"one_per_line": "Every line is a prompt.",
                                   "blank_line_between": "A prompt can have several lines. An empty line starts the next one."},
                      description="How the prompts of the box or of the .txt file are separated."),
            ParamSpec(name="limit", label="Prompt Limit", kind="integer", default=0, min=0, max=1000000,
                      description="Use only the first prompts. 0 uses all."),
            ParamSpec(name="save_embeddings_to", label="Save Encoded Prompts To", kind="string", default="",
                      placeholder="./workspace/cache/my_prompts",
                      description="Optional folder for the encoded prompts. Next time, a Text Embeddings node can read this folder "
                                  "and the text encoder is not needed."),
        ],
    )


@register_node
class TextEmbeddingsNode(BaseNode):
    spec = NodeSpec(
        type="text_embeddings", title="Text Embeddings (Files)", category="Encoders", icon="file-text", accent="#c084fc",
        description="Prompts that are already encoded: a folder or a .tar of .safetensors files, one prompt per file. The text "
                    "encoder is not loaded, so the training starts sooner.",
        inputs=[],
        outputs=[PortSpec(id="conditioning", label="Text Cond", port_type=PortType.CONDITIONING)],
        params=[
            ParamSpec(name="path", label="Folder, .tar or .safetensors", kind="string", default="./workspace/datasets/text_embeddings",
                      placeholder="./workspace/datasets/text_only_pairs.tar",
                      description="Every .safetensors file has one tensor called 'text' (or 'embeds') of the shape [tokens, features]. "
                                  "A .tar is read as it is, without unpacking."),
            ParamSpec(name="limit", label="Prompt Limit", kind="integer", default=0, min=0, max=1000000,
                      description="Use only the first files. 0 uses all."),
        ],
    )


@register_node
class NoiseClipsNode(BaseNode):
    spec = NodeSpec(
        type="noise_clips", title="Noise Clips", category="Data", icon="grid", accent="#818cf8",
        description="Sizes, durations and frame rates of the clips that the model makes from noise during a distillation. It "
                    "takes the place of a dataset: no video is read.",
        inputs=[],
        outputs=[PortSpec(id="latent", label="Noise", port_type=PortType.LATENT)],
        params=[
            ParamSpec(name="clips", label="Clips", kind="code", default=CLIPS, placeholder=CLIPS, editor="clips",
                      description="Sizes and lengths that the model practises. 'How often' sets how many of the clips have that size: "
                                  "a clip with 2 is drawn twice as often as one with 1. Sizes are adjusted to what the model can make. "
                                  "Train the sizes you want to generate: larger and longer clips take more time and VRAM."),
        ],
    )


@register_node
class Dmd2DistillationNode(BaseNode):
    spec = NodeSpec(
        type="dmd2_distillation", title="DMD2 Distillation", category="Training", icon="graduation-cap", accent="#f472b6",
        description="Teaches a LoRA to generate in a few steps, from prompts alone. The LoRA makes clips from noise; the frozen model "
                    "and a second LoRA (the fake score, which learns what the first one makes) show it how to get closer to the "
                    "full model. To continue from a finished LoRA, set 'Continue From LoRA' on the LoRA Adapter.",
        inputs=[PortSpec(id="prediction", label="Model Pred", port_type=PortType.PREDICTION)],
        outputs=[PortSpec(id="loss", label="DMD2 Loss", port_type=PortType.LOSS)],
        params=[
            ParamSpec(name="generation_steps", label="Generation Steps", kind="string", default="6, 8", placeholder="6, 8",
                      editor="numbers", suggestions=["2", "4", "6", "8", "10", "12"],
                      description="With how many steps the LoRA will be used. With several numbers, one is drawn for every clip. "
                                  "Fewer steps are harder to learn and cost quality."),
            ParamSpec(name="rounds_per_step", label="Rounds per Training Step", kind="integer", default=2, min=1, max=20,
                      description="New clips the fake score sees before every update of the LoRA. More is steadier and slower."),
            ParamSpec(name="fake_updates", label="Fake Score Updates per Clip", kind="integer", default=2, min=1, max=20,
                      description="How often the fake score learns from every clip."),
            ParamSpec(name="fake_learning_rate", label="Fake Score Learning Rate", kind="number", default=0.00012, min=1e-7, max=0.01, step=0.00001,
                      description="Learning rate of the fake score. It has to follow the LoRA, so it is about 4 times the one of the Optimizer."),
            ParamSpec(name="warmup_rounds", label="Warm-Up Rounds", kind="integer", default=0, min=0, max=1000,
                      description="Rounds in which only the fake score learns, before the first update of the LoRA. 0 chooses it: 6 for a "
                                  "new LoRA, 20 when continuing from one, none when resuming with the saved training state."),
            ParamSpec(name="ema_decay", label="Average (EMA) Decay", kind="number", default=0.92, min=0.0, max=0.9999, step=0.01,
                      description="The saved LoRA is a moving average of the training. Closer to 1 is smoother and reacts later."),
            ParamSpec(name="learn_blocks", label="Blocks That Learn", kind="string", default="", placeholder="10-25", editor="ranges",
                      description="Blocks of the LoRA that learn. The others keep their weights and stay in the saved file."),
            ParamSpec(name="learn_modules", label="Modules That Learn", kind="string", default="", placeholder="attention",
                      editor="words", suggestions=["attention", "shared"],
                      description="Parts of the LoRA that learn: 'attention' or the 'shared' layers. The others keep their weights and "
                                  "stay in the saved file. For another part, type a word of its name."),
            ParamSpec(name="keep_start", label="Hold on to the Start", kind="number", default=0.0, min=0.0, max=0.5, step=0.005,
                      description="After every step, move the LoRA this share of the way back to where it started, such as 0.01. It "
                                  "protects a LoRA that is already good. 0 turns it off."),
            ParamSpec(name="sound_weight", label="Sound Weight", kind="number", default=0.8, min=0.0, max=10.0, step=0.05,
                      description="Weight of the sound against the picture, for models that make both."),
            ParamSpec(name="noise_min", label="Lowest Noise", kind="number", default=0.05, min=0.0, max=1.0, step=0.01, group="Advanced",
                      description="Lower end of the noise at which the clips are compared, before the model's own shift."),
            ParamSpec(name="noise_max", label="Highest Noise", kind="number", default=0.78, min=0.0, max=1.0, step=0.01, group="Advanced",
                      description="Upper end of the noise at which the clips are compared, before the model's own shift."),
            ParamSpec(name="even_noise_share", label="Even Noise Share", kind="number", default=0.0, min=0.0, max=1.0, step=0.05, group="Advanced",
                      description="Share of the comparisons whose noise is drawn evenly over the whole range instead. It gives fine detail "
                                  "more weight; 0.4 was used for the MAGI-2 v4 LoRA."),
            ParamSpec(name="gradient_clamp", label="Difference Limit", kind="number", default=3.0, min=0.1, max=100.0, step=0.1, group="Advanced",
                      description="Largest difference that a single value can ask for."),
            ParamSpec(name="seed", label="Seed", kind="integer", default=42, min=0, max=2147483647, group="Advanced",
                      description="Draws the noise, prompts and clips."),
        ],
    )
