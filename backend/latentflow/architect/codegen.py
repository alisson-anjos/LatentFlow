"""Standalone export for LatentFlow Model Architect: saves model.safetensors + config.json + pure-PyTorch model.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from .blueprint import ArchitectureBlueprint, inspect_blueprint
from .modules import CompiledArchitecture


def export_standalone_model(
    model: CompiledArchitecture | Any,
    output_dir: str | Path,
    dtype: str = "bf16",
    extra_metadata: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Export compiled model weights, blueprint config.json, and standalone loader model.py."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    bp: ArchitectureBlueprint = model.blueprint
    summary = inspect_blueprint(bp)

    save_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(dtype, torch.bfloat16)
    tensors = {k: v.detach().cpu().to(save_dtype).contiguous() for k, v in model.state_dict().items()}

    metadata = {
        "lf_architect_version": "1.0",
        "lf_model_name": bp.name,
        "lf_modality": bp.modality,
        "lf_source_preset": bp.source_preset,
        "lf_total_params": str(model.exact_param_counts()["total_params"]),
        "lf_architect_blueprint": bp.model_dump_json(),
    }
    if extra_metadata:
        metadata.update({str(k): str(v) for k, v in extra_metadata.items()})

    weights_path = out / "model.safetensors"
    config_path = out / "config.json"
    code_path = out / "model.py"

    if bp.modality == "llm" and getattr(model, "tokenizer", None) is not None:
        model.tokenizer.save(str(out / "tokenizer.json"))
        metadata["lf_tokenizer"] = "tokenizer.json"
    save_file(tensors, str(weights_path), metadata=metadata)
    config_path.write_text(json.dumps({"blueprint": bp.model_dump(), "summary": summary}, indent=2), encoding="utf-8")

    # Clean standalone Python loader (zero diffusers/peft!)
    if bp.modality == "world_model":
        model_import, model_cls = "from latentflow.architect.world_model import WorldModelArchitecture", "WorldModelArchitecture"
    else:
        model_import, model_cls = "from latentflow.architect.modules import CompiledArchitecture", "CompiledArchitecture"
    tokenizer_code = ""
    if metadata.get("lf_tokenizer"):
        tokenizer_code = """
    from tokenizers import Tokenizer
    model.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))"""
    code = f'''"""Auto-generated standalone loader for {bp.name} (exported by LatentFlow Model Architect)."""

from pathlib import Path
import json
import torch
from safetensors.torch import load_file
from latentflow.architect.blueprint import ArchitectureBlueprint
{model_import}


def load_model(checkpoint_dir: str | Path = Path(__file__).parent, device: str = "cpu", dtype=torch.bfloat16):
    root = Path(checkpoint_dir)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    bp = ArchitectureBlueprint.model_validate(cfg["blueprint"])
    model = {model_cls}(bp)
    sd = load_file(str(root / "model.safetensors"))
    model.load_state_dict(sd, strict=True){tokenizer_code}
    return model.to(device=device, dtype=dtype)


if __name__ == "__main__":
    m = load_model()
    print(f"Loaded {{m.blueprint.name}} | params={{m.exact_param_counts()['total_params'] / 1e6:.2f}}M")
'''
    code_path.write_text(code, encoding="utf-8")

    return {
        "output_dir": str(out),
        "weights_path": str(weights_path),
        "config_path": str(config_path),
        "code_path": str(code_path),
        "size_mb": round(weights_path.stat().st_size / (1024 * 1024), 2),
        "total_params": model.exact_param_counts()["total_params"],
    }
