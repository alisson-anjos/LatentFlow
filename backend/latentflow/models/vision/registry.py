"""Backbone names of the Perceptual Loss node, where their weights come from and how to load them."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path
from typing import Callable

import torch
from torch import nn

from latentflow.models.common.downloads import fetch_file
from latentflow.models.common.weights import build_and_load
from latentflow.models.vision import dinov2, dinov3, siglip
from latentflow.models.vision.lpips import LpipsVGG

_LPIPS_URL = "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth"


def _single(factory: Callable[[], nn.Module], repo: str, **options) -> Callable[[torch.device, torch.dtype], nn.Module]:
    def load(device: torch.device, dtype: torch.dtype) -> nn.Module:
        return build_and_load(factory, [fetch_file(repo, "model.safetensors")], device, dtype, **options)

    return load


def _lpips_weights() -> Path:
    from huggingface_hub import constants

    target = Path(constants.HF_HOME) / "latentflow" / "lpips_vgg_v0.1.pth"
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(_LPIPS_URL, timeout=60) as response:
            data = response.read()
        target.write_bytes(data)
    return target


def _lpips(device: torch.device, dtype: torch.dtype) -> nn.Module:
    from safetensors.torch import load_file

    model = LpipsVGG()
    trunk = load_file(str(fetch_file("timm/vgg16.tv_in1k", "model.safetensors")))
    model.features.load_state_dict({k[len("features."):]: v for k, v in trunk.items() if k.startswith("features.")})
    linear = torch.load(_lpips_weights(), map_location="cpu", weights_only=True)
    for index, weight in enumerate(model.weights):
        weight.data.copy_(linear[f"lin{index}.model.1.weight"])
    return model.to(device, dtype).eval().requires_grad_(False)


#: node option -> loader
BACKBONES: dict[str, Callable[[torch.device, torch.dtype], nn.Module]] = {
    "DINOv3-ViT-L/16": _single(lambda: dinov3.DinoV3(dinov3.VIT_L16), "facebook/dinov3-vitl16-pretrain-lvd1689m"),
    "DINOv3-ViT-B/16": _single(lambda: dinov3.DinoV3(dinov3.VIT_B16), "facebook/dinov3-vitb16-pretrain-lvd1689m"),
    "DINOv2-ViT-L/14": _single(lambda: dinov2.DinoV2(dinov2.VIT_L14), "facebook/dinov2-large"),
    "SigLIP-SO400M": _single(siglip.SigLipVision, "google/siglip-so400m-patch14-384", prefixes=("vision_model.",),
                             ignore_unused=("text_model.", "logit_scale", "logit_bias", "head.")),
    "LPIPS (Alex/VGG)": _lpips,
}


def load_backbone(name: str, device: torch.device, dtype: torch.dtype) -> nn.Module:
    if name not in BACKBONES:
        raise RuntimeError(f"Vision backbone '{name}' is not implemented yet. Available: {', '.join(BACKBONES)}, FFT High-Frequency.")
    return BACKBONES[name](device, dtype).eval().requires_grad_(False)
