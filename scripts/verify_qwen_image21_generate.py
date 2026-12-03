"""Text to image (and one reference edit) with the native Qwen-Image 2.1 backend on a GPU.

    python ../scripts/verify_qwen_image21_generate.py --out /tmp/q.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from latentflow.training.backends import create_backend  # noqa: E402

PROMPTS = ("a red double-decker bus parked next to a yellow bicycle", "a handwritten sign that says HELLO on a wooden table")
EDIT = "Change the season of this photo to a snowy winter, keep everything else."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=768)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    backend = create_backend("Qwen-Image-2.1", {"architecture": "Qwen-Image-2.1"})
    backend.load_encoders()
    conditioning = [backend.encode_prompt(p) for p in PROMPTS]
    negative = backend.encode_prompt("")
    backend.release_text_encoder()
    backend.load_transformer(False)
    size = args.size
    images = [backend.sample(c, negative, size, size, args.steps, 4.0, 11) for c in conditioning]
    # edit the first result: the picture is seen by the prompt encoder and given as a reference latent
    source = images[0].convert("RGB")
    backend.transformer = None
    torch.cuda.empty_cache()
    backend.load_text_encoder()
    edit, edit_negative = backend.encode_prompt(EDIT, [source]), backend.encode_prompt("", [source])
    backend.release_text_encoder()
    reference = backend.encode_image(source)
    backend.load_transformer(False)
    images.append(backend.sample(edit, edit_negative, size, size, args.steps, 4.0, 11, [reference]))
    sheet = Image.new("RGB", (size * len(images), size + 28), (15, 15, 20))
    draw = ImageDraw.Draw(sheet)
    for index, (image, label) in enumerate(zip(images, (*PROMPTS, "edit of the first: " + EDIT))):
        sheet.paste(image.convert("RGB"), (size * index, 28))
        draw.text((size * index + 6, 8), label[:110], fill=(240, 240, 240))
    sheet.resize((sheet.width // 2, sheet.height // 2)).save(args.out, quality=93)
    print(f"saved {args.out} | peak VRAM {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB")


if __name__ == "__main__":
    main()
