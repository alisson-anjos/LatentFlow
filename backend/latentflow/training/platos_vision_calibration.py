"""Paired native visual-token calibration for unified Plato's Key bundles."""

import gc
from pathlib import Path

import torch
from PIL import Image

from latentflow.models.qwen3_vl.weights import load_vision_tower
from latentflow.training.platos_vision_adapter import train_vision_adapter, visual_features


def vision_images(folder):
    root = Path(folder).expanduser()
    if not root.is_absolute():
        root = Path(__file__).resolve().parents[3] / root
    if not folder or not root.is_dir():
        raise RuntimeError("PK-LoRA Vision: the calibration image folder does not exist.")
    files = sorted(file for file in root.rglob("*")
                   if file.is_file() and file.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    if len(files) < 4:
        raise RuntimeError("PK-LoRA Vision needs at least four images. Use an image dataset or choose a separate vision folder.")
    return files


def calibrate_vision(donor, target, folder, device, *, steps, rank, alpha, learning_rate,
                     should_stop=lambda: False, on_step=lambda step, loss: None):
    from latentflow.engine.platos_key_engine import fit_ridge_key

    files = vision_images(folder)
    images = []
    for file in files:
        with Image.open(file) as image:
            images.append(image.convert("RGB"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    target_tower = load_vision_tower(target, device, dtype)
    targets = []
    try:
        with torch.no_grad():
            for image in images:
                if should_stop():
                    raise RuntimeError("Vision calibration stopped.")
                targets.append(visual_features(target_tower, image, device, 256 * 256).float().cpu())
    finally:
        del target_tower
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    donor_tower = load_vision_tower(donor, device, dtype)
    try:
        with torch.no_grad():
            source = [visual_features(donor_tower, image, device, 256 * 256).float().cpu() for image in images]
        if any(s.shape[0] != t.shape[0] for s, t in zip(source, targets)):
            raise RuntimeError("Donor and target vision token grids differ; this pair is not supported.")
        key = fit_ridge_key(torch.cat(source), torch.cat(targets), ridge_lambda=10.)
        pairs = train_vision_adapter(donor_tower, images, targets, key, device=device, steps=steps,
                                     rank=rank, alpha=alpha, learning_rate=learning_rate,
                                     should_stop=should_stop, on_step=on_step)
        return key, pairs
    finally:
        del donor_tower
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
