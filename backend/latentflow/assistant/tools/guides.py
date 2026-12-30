"""LatentFlow's own guides (docs/*.md), read on demand instead of filling the prompt with them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from latentflow.assistant.tools.base import Tool, text

DOCS = Path(__file__).resolve().parents[4] / "docs"
#: guides worth a model's attention, with what each answers
GUIDES = {
    "ADVANCED_WORKFLOWS": "language pretraining, tokenizers, PPO, benchmarks, KTO, GRPO, FP8, ONNX controls, video and LoRA grids",
    "DATASETS": "dataset layouts per task (T2I, edit, T2V, FL2V, R2V, V2V, A2V), reference folders, optional references, captions, loss masks",
    "NATIVE_MODELS": "all supported model families, verification status, memory needs, local ComfyUI files",
    "NODES": "every node with every setting and what each choice does (long: prefer get_node_type for one node)",
    "MODEL_ARCHITECT": "from-scratch modular DiT/Omni/Audio/World-Model builder, cloning checkpoints, Euler sampling and export",
    "MODEL_ATLAS": "live 3D/graph activation & gradient tracing and replay during training",
    "MULTI_GPU": "native pure-PyTorch pytorch_block_parallel and pytorch_data_parallel setup and VRAM measurements",
    "GROUNDED_SEGMENTATION": "VLM-grounded referring segmentation training and evaluation",
    "MAGI2_LORA": "MAGI-2 LoRA from videos with sound or pictures: versions of the model, dataset, settings",
    "MAGI2_DMD2": "MAGI-2 few-step distillation from prompts (DMD2), continuing a finished LoRA, training only some blocks",
    "H3_LOCAL_RESIDUAL": "MiniMax-H3 local residual / track-guided training workflow",
    "H3_SPATIAL_KEY": "MiniMax-H3 Video Merged Middle (1x4x4 tokens in the middle blocks) and the Spatial Plato's Key",
    "H3_DETAIL_REPAIR": "MiniMax-H3 Video pairs with melted detail (Melted Detail Pairs node) and the LoRA that repairs them",
    "H3_PATCH_PLAN": "MiniMax-H3 Video Patch Plan (fewer, larger tokens) and Distill from Base",
    "H3_SELF_BINDING": "MiniMax-H3 self-binding alignment",
    "MODELS_AND_GUIDE_LATENTS": "Guide Latents + Reference RoPE architecture notes",
    "EXTENDING_NODES_AND_BACKENDS": "how to add custom nodes, transforms, streams, losses, and model backends",
    "ARCHITECTURE": "high-level Studio, compiler, execution engine and training architecture",
    "ASSISTANT": "this assistant: providers, tools, approvals",
    "DEPLOYMENT_AND_RUNPOD": "Docker, cloud GPUs, multi GPU, authentication",
    "MCP_SERVER": "the MCP server and its tools",
}
LIMIT = 12000


async def read_guide(name: str, find: str = "") -> Any:
    key = name.upper().removesuffix(".MD")
    if key not in GUIDES or not (DOCS / f"{key}.md").is_file():
        return {"guides": GUIDES}
    content = (DOCS / f"{key}.md").read_text(encoding="utf-8")
    if find:  # the sections that mention the words, instead of the whole guide
        parts = content.split("\n## ")
        content = "\n## ".join(p for p in parts if find.lower() in p.lower()) or f"'{find}' is not in {key}."
    return content[:LIMIT] + ("\n[cut: ask again with 'find' for a part]" if len(content) > LIMIT else "")


GUIDE_TOOLS = [
    Tool("read_guide", "Read a LatentFlow guide: " + "; ".join(f"{k}: {v}" for k, v in GUIDES.items()) + ".",
         {"name": text("Guide name, e.g. DATASETS"), "find": text("Optional words: only the sections that mention them")},
         read_guide, ("name",)),
]
