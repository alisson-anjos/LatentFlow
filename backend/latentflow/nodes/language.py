"""Standalone language-model workflows use DATASET wires for structured records."""
from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, PortSpec, PortType
from latentflow.transforms.base import choice, flag, integer, number, text


def port(key, label, kind=PortType.DATASET, required=True):
    return PortSpec(id=key, label=label, port_type=kind, required=required)


model = port("model", "Language model", PortType.MODEL)
data = port("data", "Dataset")
tokens = port("tokens", "Token sequences")
pairs = port("pairs", "Preference pairs")
metrics = port("metrics", "Telemetry Stream", PortType.METRICS)
optimizer = port("optimizer", "Optimizer", PortType.OPTIMIZER, False)
reward = port("reward", "Reward", PortType.REWARD)
length = integer("length", "Sequence length", 1024, 8, 32768)
steps = (integer("steps", "Steps", 10, 1, 100000), number("lr", "Learning Rate", .0001, .0000001, .1, .00001))
generation = integer("new_tokens", "Generated tokens", 64, 1, 4096)


def define(name, title, description, inputs, outputs, params=()):
    spec = NodeSpec(type=name, title=title, description=description, category="Training",
                    icon="book-open", accent="#22d3ee", inputs=list(inputs), outputs=list(outputs), params=list(params))
    register_node(type(name, (BaseNode,), {"spec": spec}))


define("llm_dataset_loader", "LLM Dataset", "Read JSONL, Parquet, text or a Hugging Face dataset.",
       [], [data], [text("path", "Dataset path"), integer("limit", "Record limit", 1000, 1, 1000000)])
define("llm_model", "Language Model", "Load a local or Hugging Face model with LoRA adapters.",
       [], [model], [text("path", "Model path"), integer("rank", "LoRA Rank", 8, 1, 256),
                     choice("precision", "Precision", ("FP32", "BF16", "NF4", "FP8")), flag("vision", "Vision model"),
                     flag("freeze_vision", "Freeze vision tower", True), flag("freeze_projector", "Freeze projector", True),
                     flag("freeze_language", "Freeze language model")])
define("llm_chat_formatter", "Chat Formatter", "Apply the tokenizer template and mask non-assistant tokens.",
       [model, data], [tokens], [length, flag("assistant", "Assistant only", True)])
define("llm_sequence_packer", "Sequence Packer", "Pack sequences with independent attention blocks.",
       [tokens], [tokens], [length])
define("llm_preference_formatter", "Preference Formatter", "Prepare chosen and rejected answers for alignment.",
       [data, model], [pairs], [length])
define("llm_synthetic_generator", "Synthetic Answers", "Generate answers for dataset prompts.", [model, data], [data], [generation])
define("llm_sft_loss", "LLM Supervised Training", "Train and save an adapter using causal cross-entropy.",
       [model, tokens, optimizer], [model, metrics], [*steps, number("neftune", "NEFTune", 0, 0, 100, .1),
       number("kl", "KL weight", 0, 0, 10, .01), number("moe", "Router weight", 0, 0, 1, .001)])
define("llm_evaluator", "LLM Evaluation", "Measure perplexity and generate a fixed sample.",
       [model, tokens], [metrics], [text("prompt", "Prompt"), generation])
define("llm_alignment_objective", "Preference Training", "Train an adapter on ranked responses.",
       [model, pairs, optimizer], [model, metrics], [*steps, choice("objective", "Objective", ("DPO", "SimPO", "ORPO", "KTO")),
                                        number("beta", "Beta", .1, .001, 10, .01)])
define("llm_reward_verifier", "Answer Verifier", "Check answers against JSON syntax, a pattern or an expected value.",
       [data], [reward, data], [choice("mode", "Mode", ("JSON", "Regex", "Exact")), text("expected", "Expected answer")])
define("model_export_gguf", "GGUF Export", "Convert a local model with llama.cpp and write an Ollama Modelfile.",
       [model], [port("file", "Model File", PortType.MODEL_FILE)], [choice("quant", "Quantization", ("Q4_K_M", "Q8_0"))])
define("llm_grpo", "Group Relative Policy Optimization", "Sample answers and train with group-relative rewards.",
       [model, data, optimizer], [model, metrics], [*steps, generation, integer("group", "Group size", 4, 2, 16),
       number("beta", "Beta", .04, 0, 10, .01), choice("mode", "Mode", ("JSON", "Regex", "Exact")),
       text("expected", "Expected answer")])
