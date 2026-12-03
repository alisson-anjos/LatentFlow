"""Check a trained LatentFlow LoRA two ways.

1. Merged into the official reference transformer by key name (``W += up @ down * alpha / rank``) it must
   give the same output as LatentFlow with the LoRA loaded: the file is what it claims to be.
2. Images with the same seed, without and with the LoRA, are written to ``--out``.

    python ../scripts/verify_flux2_lora.py --reference .../src/flux2 --transformer base.safetensors \
        --lora trained.safetensors --data folder_with_training_images --prompt "a photo of sks dog on a sofa" --out sheet.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend"))
sys.path.insert(0, str(HERE))

from latentflow.models.common.lora import PREFIX, inject_lora, load_lora, matching_linears  # noqa: E402
from latentflow.models.flux2_native import sampling  # noqa: E402
from latentflow.training.backends import create_backend  # noqa: E402
from latentflow.training.backends.flux2_klein import DEFAULT_TARGETS  # noqa: E402
from verify_flux2_parity import reference_module  # noqa: E402


def layer_names(state: dict) -> list[str]:
    return sorted({k[len(PREFIX) : -len(".lora_down.weight")] for k in state if k.endswith(".lora_down.weight")})


def compare_with_reference(args, backend, device: torch.device) -> bool:
    state = load_file(str(args.lora))
    generator = torch.Generator("cpu").manual_seed(0)
    tokens, ids = sampling.image_tokens(torch.randn((1, 128, 24, 32), generator=generator).to(device))
    context = (torch.randn((1, 64, 7680), generator=generator) * 0.5).to(device)
    context_ids = sampling.text_ids(1, 64, device)
    t = torch.tensor([0.6], device=device)

    ours = backend.files.transformer(device, torch.float32)
    names = matching_linears(ours, DEFAULT_TARGETS)
    inject_lora(ours, DEFAULT_TARGETS, int(state[f"{PREFIX}{names[0]}.lora_down.weight"].shape[0]), float(state[f"{PREFIX}{names[0]}.alpha"]))
    load_lora(ours, args.lora)
    with torch.no_grad():
        mine = ours(tokens, ids, t, context, context_ids).cpu()
    del ours
    torch.cuda.empty_cache()

    base = {k: v.float() for k, v in load_file(str(args.transformer)).items()}
    for name in layer_names(state):
        down, up = state[f"{PREFIX}{name}.lora_down.weight"].float(), state[f"{PREFIX}{name}.lora_up.weight"].float()
        base[f"{name}.weight"] += (up @ down) * (float(state[f"{PREFIX}{name}.alpha"]) / down.shape[0])
    model = reference_module(args.reference, "model")
    with torch.device("meta"):
        theirs = model.Flux2(model.Klein4BParams())
    theirs.load_state_dict({k: v.to(device) for k, v in base.items()}, assign=True)
    theirs.eval()
    with torch.no_grad():
        expected = theirs(tokens, ids, t, context, context_ids, None).cpu()
    del theirs, base
    torch.cuda.empty_cache()
    error = ((mine - expected).norm() / expected.norm()).item()
    print(f"{'PASS' if error < 1e-4 else 'FAIL'} LoRA merged into the reference gives our output | layers {len(layer_names(state))} relative error {error:.2e}")
    return error < 1e-4


def render(args, backend) -> None:
    backend.load_encoders()
    conditioning = [backend.encode_prompt(p) for p in args.prompt]
    negative = backend.encode_prompt("")
    backend.release_text_encoder()
    backend.load_transformer(False)

    def generate() -> list[Image.Image]:
        return [backend.sample(c, negative, 512, 512, 28, 4.0, 123) for c in conditioning]

    base = generate()
    state = load_file(str(args.lora))
    rank = next(v.shape[0] for k, v in state.items() if k.endswith(".lora_down.weight"))
    alpha = float(next(v for k, v in state.items() if k.endswith(".alpha")))
    backend.add_lora(rank, alpha, "", False)
    load_lora(backend.transformer, args.lora)
    tuned = generate()
    data = [Image.open(f).convert("RGB").resize((512, 512)) for f in sorted(args.data.glob("*.jp*g"))[:3]]
    sheet = Image.new("RGB", (512 * 3, (512 + 30) * 3), (15, 15, 20))
    draw = ImageDraw.Draw(sheet)
    top = 0
    for label, row in (("TRAINING DATA", data), ("BASE model (same seed)", base), ("WITH the trained LoRA (same seed)", tuned)):
        draw.text((8, top + 9), label, fill=(240, 240, 240))
        top += 30
        for index, image in enumerate(row):
            sheet.paste(image, (index * 512, top))
        top += 512
    sheet.resize((sheet.width // 2, sheet.height // 2)).save(args.out, quality=93)
    print(f"saved {args.out}")


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--reference", "--transformer", "--lora", "--data", "--out"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--prompt", action="append", required=True)
    args = parser.parse_args()
    backend = create_backend("FLUX.2", {"model_source": "local_safetensors_or_folder", "local_model_path": str(args.transformer)})
    passed = compare_with_reference(args, backend, torch.device("cuda"))
    render(args, backend)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
