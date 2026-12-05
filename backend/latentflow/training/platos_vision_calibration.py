"""Paired native visual-token calibration for unified Plato's Key bundles."""

import gc
from pathlib import Path

import torch
from PIL import Image

from latentflow.models.qwen3_vl.weights import load_vision_tower
from latentflow.training.platos_vision_adapter import VisualTokens, train_vision_adapter, visual_tokens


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
                     donor_backend="native", target_backend="native",
                     should_stop=lambda: False, on_step=lambda step, loss: None):
    from latentflow.engine.platos_key_engine import fit_ridge_key

    files = vision_images(folder)
    images = []
    for file in files:
        with Image.open(file) as image:
            images.append(image.convert("RGB"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    def load(source, backend):
        if backend == "transformers":
            from latentflow.vlm.features import load_spatial_vision_features

            tower, features = load_spatial_vision_features(source, device, dtype)
            return tower, lambda image, max_pixels: VisualTokens(*features(image, max_pixels))
        tower = load_vision_tower(source, device, dtype)
        return tower, lambda image, max_pixels: visual_tokens(tower, image, device, max_pixels)

    target_tower, extract_target = load(target, target_backend)
    targets = []
    try:
        with torch.no_grad():
            for image in images:
                if should_stop():
                    raise RuntimeError("Vision calibration stopped.")
                features = extract_target(image, 256 * 256)
                targets.append(VisualTokens(features.tokens.float().cpu(), features.grid))
    finally:
        del target_tower, extract_target
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    donor_tower, extract_donor = load(donor, donor_backend)
    try:
        with torch.no_grad():
            source = [
                extract_donor(image, 256 * 256).on_grid(target.grid).float().cpu()
                for image, target in zip(images, targets)
            ]
        validation = list(range(4, len(images), 5)) or [len(images) - 1]
        validation_ids = set(validation)
        fit = [i for i in range(len(images)) if i not in validation_ids]
        key = fit_ridge_key(torch.cat([source[i] for i in fit]),
                            torch.cat([targets[i].tokens for i in fit]), ridge_lambda=10.)
        from latentflow.engine.platos_key_engine import evaluate_key

        val_targets = torch.cat([targets[i].tokens for i in validation])
        before = evaluate_key(key, torch.cat([source[i] for i in validation]), val_targets)
        pairs = train_vision_adapter(donor_tower, [images[i] for i in fit], [targets[i] for i in fit],
                                     key, device=device, steps=steps,
                                     rank=rank, alpha=alpha, learning_rate=learning_rate,
                                     should_stop=should_stop, on_step=on_step, extract=extract_donor)
        with torch.no_grad():
            val_donor = torch.cat([
                extract_donor(images[i], 256 * 256).on_grid(targets[i].grid).float().cpu() for i in validation
            ])
        after = evaluate_key(key, val_donor, val_targets)
        key.metadata.update(vision_validation_mse_linear=str(before["mse"]),
                            vision_validation_mse_adapter=str(after["mse"]),
                            vision_validation_cosine_adapter=str(after["cosine_sim"]),
                            vision_validation_images=str(len(validation)))
        return key, pairs
    finally:
        del donor_tower, extract_donor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()



def append_vision_adapter(base_key, output, donor, target, folder, device, *, rank, alpha, **kwargs):
    """Train and bundle a vision adapter while preserving an existing linear text projection."""
    from safetensors import safe_open
    from latentflow.engine.platos_key_engine import PlatosKeyResult
    from latentflow.models.common.platos_bundle import save_bundle

    base_key, output = Path(base_key), Path(output)
    if base_key.resolve() == output.resolve():
        raise ValueError("Choose a separate output file for the vision bundle.")
    with safe_open(str(base_key), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") != "platos_key_v1" or any(
            tag.startswith(("te_lora.", "vis_lora.", "vision_")) for tag in handle.keys()
        ):
            raise ValueError("Vision adapter training expects a linear Plato's Key without bundled adapters.")
        values = {name: handle.get_tensor(name) for name in ("R", "scale", "donor_mean", "target_mean")}
    key = PlatosKeyResult(**values, metadata={**metadata, "variant": "vision_adapter"})
    vision_key, pairs = calibrate_vision(donor, target, folder, device, rank=rank, alpha=alpha, **kwargs)
    save_bundle(key, output, text_pairs={}, text_rank=rank, text_alpha=alpha,
                vision_key=vision_key, vision_pairs=pairs, vision_rank=rank, vision_alpha=alpha)
    return vision_key.metadata
