"""Where Ideogram 4 files come from: Ideogram 4 DiT (bf16 or FP8 weight_scale), FLUX.2 32ch VAE, Qwen3-VL-8B."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from latentflow.models.common.downloads import fetch_file, fetch_folder
from latentflow.models.common.weights import build_and_load, vae_weight_files
from latentflow.models.flux2_native.autoencoder import Flux2AutoEncoder
from latentflow.models.flux2_native.vae_keys import to_native
from latentflow.models.ideogram4.transformer import Ideogram4_6Transformer2DModel, Ideogram4Transformer2DModel
from latentflow.models.qwen_text.encoder import PRECISIONS, TextFeatureEncoder, build_language_model, config_from

REPO = "ideogram-ai/ideogram-4"
REPO_4_6 = "ideogram-ai/Ideogram-4.6-dev-Comfy"
DIT_FILE_4_6_BF16 = "diffusion_models/ideogram_4.6_bf16.safetensors"
DIT_FILE_4_6_INT8 = "diffusion_models/ideogram_4.6_int8_convrot.safetensors"
VAE_FILE_4_6 = "vae/flux2-vae.safetensors"
QWEN3_VL_REPO = "Qwen/Qwen3-VL-8B-Instruct"
VAE_REPO = "Comfy-Org/flux2-dev"
VAE_FILE = "split_files/vae/flux2-vae.safetensors"
MAX_TOKENS = 512


def fold_fp8_weight_scales(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """Fold per-output-channel FP8 ``.weight_scale`` tensors back into bf16/float weights when present."""
    if not any(k.endswith(".weight_scale") for k in state_dict):
        return state_dict
    out: dict[str, Tensor] = {}
    scales = {k[: -len(".weight_scale")]: v for k, v in state_dict.items() if k.endswith(".weight_scale")}
    for k, v in state_dict.items():
        if k.endswith(".weight_scale"):
            continue
        if k.endswith(".weight"):
            base = k[: -len(".weight")]
            sc = scales.get(base)
            if sc is not None and v.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                out[k] = (v.float() * sc.float().view(-1, *([1] * (v.ndim - 1)))).to(torch.bfloat16)
                continue
        out[k] = v
    return out


class Ideogram4Files:
    def __init__(self, dit_params: dict[str, Any]) -> None:
        self.repo = str(dit_params.get("model_id") or REPO)
        self.vae_path = str(dit_params.get("sampling_vae_path") or "")
        self.te_precision = str(dit_params.get("text_encoder_precision") or "")
        self.local: Path | None = None
        if str(dit_params.get("model_source")) == "local_safetensors_or_folder":
            path = Path(str(dit_params.get("local_model_path", ""))).expanduser()
            if not path.exists():
                raise RuntimeError(f"Local model path not found: {path}")
            self.local = path

    def transformer(self, device: torch.device, dtype: torch.dtype) -> Ideogram4Transformer2DModel:
        source = self.local or fetch_folder(self.repo, ["transformer/*.safetensors"]) / "transformer"
        files = [source] if source.is_file() else sorted(source.glob("*.safetensors"))
        return build_and_load(
            Ideogram4Transformer2DModel,
            files,
            device,
            dtype,
            prefixes=("model.diffusion_model.", "diffusion_model.", "transformer."),
            convert=fold_fp8_weight_scales,
        )

    def autoencoder(self, device: torch.device, dtype: torch.dtype) -> Flux2AutoEncoder:
        return build_and_load(
            Flux2AutoEncoder,
            vae_weight_files(self.vae_path, lambda: [fetch_file(VAE_REPO, VAE_FILE)]),
            device,
            dtype,
            ignore_unused=("bn.num_batches_tracked", "bn.running_mean", "bn.running_var"),
            convert=to_native,
        )

    def text_encoder(self, device: torch.device, dtype: torch.dtype) -> TextFeatureEncoder:
        from tokenizers import Tokenizer

        cfg_path = fetch_file(QWEN3_VL_REPO, "config.json")
        cfg, prefixes = config_from(json.loads(cfg_path.read_text(encoding="utf-8")))
        folder = fetch_folder(QWEN3_VL_REPO, ["*.safetensors"])
        quant = PRECISIONS.get(self.te_precision.lower(), None)
        model = build_language_model(cfg, sorted(folder.glob("*.safetensors")), prefixes, device, dtype, quant)
        tok = Tokenizer.from_file(str(fetch_file(QWEN3_VL_REPO, "tokenizer.json")))
        return TextFeatureEncoder(model, tok, device)


class Ideogram4_6Files(Ideogram4Files):
    """Weight loader for ``ideogram-ai/Ideogram-4.6-dev-Comfy`` (single-file BF16/INT8) or ``ideogram-ai/Ideogram-4.6-dev`` (sharded Diffusers layout)."""

    def __init__(self, dit_params: dict[str, Any]) -> None:
        super().__init__(dit_params)
        self.repo = str(dit_params.get("model_id") or REPO_4_6)
        self.quantization = str(dit_params.get("quantization") or "bf16").lower()

    def transformer(self, device: torch.device, dtype: torch.dtype) -> Ideogram4_6Transformer2DModel:
        if self.local is not None:
            if self.local.is_file():
                files = [self.local]
            else:
                tf_dir = self.local / "transformer" if (self.local / "transformer").is_dir() else self.local
                files = sorted(tf_dir.glob("*.safetensors"))
        elif "comfy" in self.repo.lower():
            dit_file = DIT_FILE_4_6_INT8 if "int8" in self.quantization else DIT_FILE_4_6_BF16
            files = [fetch_file(self.repo, dit_file)]
        else:
            source = fetch_folder(self.repo, ["transformer/*.safetensors"]) / "transformer"
            files = sorted(source.glob("*.safetensors"))
        return build_and_load(
            Ideogram4_6Transformer2DModel,
            files,
            device,
            dtype,
            prefixes=("model.diffusion_model.", "diffusion_model.", "transformer."),
            convert=fold_fp8_weight_scales,
        )
