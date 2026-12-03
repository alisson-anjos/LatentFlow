"""Generate images with only LatentFlow code, to check tokenizer, text encoder, transformer, sampler and VAE.

    python ../scripts/verify_flux2_generate.py --transformer /path/to/flux-2-klein-base-4b.safetensors --out sheet.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from latentflow.training.backends import create_backend  # noqa: E402

PROMPTS = (
    "a red double-decker bus parked next to a yellow bicycle",
    "a handwritten sign that says HELLO on a wooden table",
    "an astronaut riding a white horse on the moon",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transformer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--architecture", default="FLUX.2-Klein-4B")
    args = parser.parse_args()
    backend = create_backend("FLUX.2", {"architecture": args.architecture, "model_source": "local_safetensors_or_folder",
                                        "local_model_path": str(args.transformer)})
    backend.load_encoders()
    conditioning = [backend.encode_prompt(p) for p in PROMPTS]
    negative = backend.encode_prompt("")
    backend.release_text_encoder()
    backend.load_transformer(False)
    sheet = Image.new("RGB", (args.size * len(PROMPTS), args.size + 28), (15, 15, 20))
    draw = ImageDraw.Draw(sheet)
    for index, (prompt, cond) in enumerate(zip(PROMPTS, conditioning)):
        image = backend.sample(cond, negative, args.size, args.size, args.steps, 4.0, 11)
        sheet.paste(image, (args.size * index, 28))
        draw.text((args.size * index + 6, 8), prompt, fill=(240, 240, 240))
    sheet.resize((sheet.width // 2, sheet.height // 2)).save(args.out, quality=93)
    print(f"saved {args.out} | peak VRAM {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB")


if __name__ == "__main__":
    main()
