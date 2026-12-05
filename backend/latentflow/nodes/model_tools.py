"""Nodes that work on model files: pick, convert, extract a LoRA, save."""

from __future__ import annotations

from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType
from latentflow.engine.model_tools.extract import METHODS
from latentflow.engine.model_tools.hf_compressed import TARGETS
from latentflow.engine.model_tools.calibration import DEFAULT_DATA
from latentflow.engine.model_tools.quantize import DEFAULT_SKIP, FORMATS, ROUNDINGS, TABLES

_ACCENT = "#14b8a6"


def _file_port(identifier: str, label: str) -> PortSpec:
    return PortSpec(id=identifier, label=label, port_type=PortType.MODEL_FILE)


@register_node
class ModelFileNode(BaseNode):
    spec = NodeSpec(
        type="model_file", title="Model File", category="Model Tools", icon="file", accent=_ACCENT,
        description="A model to convert: one .safetensors file, a folder of shards, or a Hugging Face repository id "
                    "(weights, configuration and tokenizer are downloaded; repository code never is). LoRA tools take one file.",
        outputs=[_file_port("file", "Model File")],
        params=[ParamSpec(name="path", label="Model Path, Folder or HF Repo", kind="string", default="",
                          placeholder="./workspace/models/model.safetensors, ./workspace/models/my_model/ or Qwen/Qwen4-35B-A3B")],
    )


@register_node
class ModelQuantizeNode(BaseNode):
    spec = NodeSpec(
        type="model_quantize", title="Quantize / Convert Model", category="Model Tools", icon="cpu", accent=_ACCENT,
        description="Converts the weight matrices of any model, including stacked mixture-of-experts weights: integer "
                    "W8A8 to W3A8, W4A4 and W4A16, int8 (ConvRot), nvfp4, fp8, bf16 or fp16. Weights are rounded to nearest, "
                    "or calibrated with GPTQ on sample text for language and vision language models. Sharded models are "
                    "converted one shard at a time into a folder. Connect a Save Model node.",
        inputs=[_file_port("file", "Model File")], outputs=[_file_port("result", "Converted Model")],
        params=[
            ParamSpec(name="target", label="Target", kind="select", default=TARGETS[0], options=list(TARGETS),
                      description="Who loads the file: ComfyUI and LatentFlow, or Hugging Face transformers / vLLM."),
            ParamSpec(name="format", label="Weight Format", kind="select", default=FORMATS[0], options=list(FORMATS)),
            ParamSpec(name="skip_layers", label="Keep in Float (names containing)", kind="string", default=DEFAULT_SKIP,
                      description="Comma separated. Matrices whose name contains one of these are copied unchanged."),
            ParamSpec(name="embedding_tables", label="Embedding Tables", kind="select", default=TABLES[0],
                      options=list(TABLES),
                      description="Large embedding tables (token embeddings, n-gram tables): int8 with one scale per "
                                  "row halves them with almost no change, since they are only looked up. Any "
                                  "safetensors reader can expand them: weight x weight_scale."),
            ParamSpec(name="rounding", label="Rounding", kind="select", default=ROUNDINGS[0], options=list(ROUNDINGS),
                      description="Round to nearest needs nothing else. GPTQ runs the model on sample text and picks the "
                                  "rounding that changes each layer's outputs least: much better at 4 bits and below."),
            ParamSpec(name="calibration_data", label="Calibration Text", kind="string", default=DEFAULT_DATA,
                      description="GPTQ only: a .txt, .jsonl or .parquet file, a folder of them, or a Hugging Face dataset id."),
            ParamSpec(name="calibration_samples", label="Calibration Samples", kind="integer", default=128, min=8, max=2048,
                      description="GPTQ only: how many text windows run through the model."),
            ParamSpec(name="calibration_tokens", label="Tokens per Sample", kind="integer", default=512, min=64, max=8192,
                      description="GPTQ only: the length of each text window."),
        ],
    )


@register_node
class LoraExtractNode(BaseNode):
    spec = NodeSpec(
        type="lora_extract", title="Extract LoRA", category="Model Tools", icon="layers", accent=_ACCENT,
        description="The difference between a tuned model and its base, reduced to a LoRA (ComfyUI key names). Connect a Save Model node.",
        inputs=[_file_port("base", "Base Model"), _file_port("tuned", "Tuned Model")],
        outputs=[_file_port("result", "LoRA")],
        params=[
            ParamSpec(name="method", label="Rank Selection", kind="select", default=METHODS[0], options=list(METHODS)),
            ParamSpec(name="rank", label="Rank (or Largest Rank)", kind="integer", default=32, min=1, max=1024),
            ParamSpec(name="threshold", label="Threshold", kind="number", default=0.9, min=0.0, max=1.0, step=0.01,
                      visible_when={"method": list(METHODS[1:])},
                      description="Frobenius: share of the norm of the difference to keep. Ratio: smallest singular value relative to the largest."),
            ParamSpec(name="minimum_change", label="Ignore Changes Below", kind="number", default=0.0001, min=0.0, max=1.0, step=0.0001),
        ],
    )


@register_node
class LoraMergeNode(BaseNode):
    spec = NodeSpec(
        type="lora_merge", title="Merge LoRA into Model", category="Model Tools", icon="layers", accent=_ACCENT,
        description="Writes a LoRA into the weights of its base model. Connect a Save Model node.",
        inputs=[_file_port("base", "Base Model"), _file_port("lora", "LoRA")], outputs=[_file_port("result", "Merged Model")],
        params=[ParamSpec(name="strength", label="Strength", kind="number", default=1.0, min=-10.0, max=10.0, step=0.05)],
    )


@register_node
class LoraResizeNode(BaseNode):
    spec = NodeSpec(
        type="lora_resize", title="Resize LoRA", category="Model Tools", icon="layers", accent=_ACCENT,
        description="Lowers the rank of an existing LoRA (smaller file). Connect a Save Model node.",
        inputs=[_file_port("lora", "LoRA")], outputs=[_file_port("result", "Resized LoRA")],
        params=[
            ParamSpec(name="method", label="Rank Selection", kind="select", default=METHODS[1], options=list(METHODS)),
            ParamSpec(name="rank", label="Rank (or Largest Rank)", kind="integer", default=32, min=1, max=1024),
            ParamSpec(name="threshold", label="Threshold", kind="number", default=0.95, min=0.0, max=1.0, step=0.01,
                      visible_when={"method": list(METHODS[1:])},
                      description="Frobenius: share of the LoRA's norm to keep. Ratio: smallest singular value relative to the largest."),
        ],
    )


@register_node
class ModelSaveNode(BaseNode):
    spec = NodeSpec(
        type="model_save", title="Save Model", category="Model Tools", icon="save", accent=_ACCENT,
        description="Runs the connected conversion, extraction, merge or resize and writes the file.",
        inputs=[_file_port("model", "Model / LoRA to Write")],
        params=[
            ParamSpec(name="output_path", label="Output File", kind="string", default="./workspace/models/converted/model.safetensors"),
            ParamSpec(name="overwrite", label="Overwrite an Existing File", kind="boolean", default=False),
            ParamSpec(name="single_file", label="Single File", kind="boolean", default=False,
                      description="A sharded model is written as one .safetensors file (the form ComfyUI loads) "
                                  "instead of a folder of shards with its configuration."),
        ],
    )
