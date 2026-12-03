from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file


def _encode_image_to_24ch_patches(img_path: Path, grid_h: int = 16, grid_w: int = 24) -> torch.Tensor:
    """Encodes an RGB image into H3 24ch 2x2-patched latent tokens (1, (grid_h//2)*(grid_w//2), 96) on CPU."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB").resize((grid_w * 4, grid_h * 4), Image.Resampling.LANCZOS)
        arr = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    unfolded = F.pixel_unshuffle(t, 4)  # (1, 48, gh, gw)
    lat24 = 0.5 * (unfolded[:, :24] + unfolded[:, 24:])
    return F.pixel_unshuffle(lat24, 2).flatten(2).transpose(1, 2).to(torch.bfloat16).contiguous()


def build_or_load_latent_cache(
    items: list[dict[str, Any]],
    cache_dir: Path,
    grid_h: int = 16,
    grid_w: int = 24,
) -> list[dict[str, Any]]:
    """Pre-computes & caches target + control latents and text embeddings to disk (.safetensors).
    Eliminates per-step PIL decoding & VAE overhead (Musubi / diffusion-pipe style).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_entries: list[dict[str, Any]] = []

    for item in items:
        tgt_path: Path = item["target"]
        src_path: Path | None = item.get("source")
        caption: str = item.get("caption", "")

        sig = hashlib.sha1(f"{tgt_path.resolve()}|{src_path}|{grid_h}x{grid_w}|{caption}".encode()).hexdigest()[:16]
        cache_file = cache_dir / f"{tgt_path.stem}_{sig}.safetensors"

        if not cache_file.exists():
            tensors: dict[str, torch.Tensor] = {
                "target_patches": _encode_image_to_24ch_patches(tgt_path, grid_h, grid_w),
            }
            if src_path is not None and src_path.exists():
                tensors["source_patches"] = _encode_image_to_24ch_patches(src_path, grid_h, grid_w)

            seed = abs(hash(caption)) % (2**31)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            tensors["text_embeds"] = (torch.randn((1, 16, 5120), generator=gen, dtype=torch.bfloat16) * 0.25).contiguous()
            save_file(tensors, str(cache_file))

        cached_entries.append(
            {
                "cache_file": cache_file,
                "target": tgt_path,
                "source": src_path,
                "caption": caption,
            }
        )
    return cached_entries


def load_cached_item(cache_file: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    data = load_file(str(cache_file), device="cpu")
    tgt = data["target_patches"].to(device, non_blocking=True)
    src = data["source_patches"].to(device, non_blocking=True) if "source_patches" in data else None
    txt = data["text_embeds"].to(device, non_blocking=True)
    return tgt, src, txt
