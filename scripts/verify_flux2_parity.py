"""Compare LatentFlow's FLUX.2 modules with the official Black Forest Labs reference (pure PyTorch).

Run from ``backend/`` on a GPU machine:

    python ../scripts/verify_flux2_parity.py --reference /path/to/flux2/src/flux2 --transformer /path/to/flux-2-klein-base-4b.safetensors

The reference code is only read from the given folder; it is not part of LatentFlow.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from latentflow.models.flux2_native import sampling  # noqa: E402
from latentflow.models.flux2_native.vae_keys import to_native  # noqa: E402
from latentflow.models.flux2_native.weights import VAE_FILE, VAE_REPO, Flux2Files  # noqa: E402

FAILURES: list[str] = []


def check(name: str, passed: bool, detail: str) -> None:
    print(f"{'PASS' if passed else 'FAIL'} {name} | {detail}", flush=True)
    if not passed:
        FAILURES.append(name)


def reference_module(folder: Path, name: str):
    spec = importlib.util.spec_from_file_location(f"flux2_reference_{name}", folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def compare_transformer(files: Flux2Files, folder: Path, device: torch.device) -> None:
    # float32 without autocast: autocast would lower the precision of the reference's position angles
    dtype = torch.float32
    generator = torch.Generator("cpu").manual_seed(0)
    latent = torch.randn((2, 128, 24, 32), generator=generator).to(device, dtype)
    tokens, ids = sampling.image_tokens(latent)
    context = (torch.randn((2, 64, files.variant.transformer.context_dim), generator=generator) * 0.5).to(device, dtype)
    context_ids = sampling.text_ids(2, 64, device)
    t = torch.tensor([0.8, 0.2], device=device, dtype=dtype)

    ours = files.transformer(device, dtype)
    with torch.no_grad():
        mine = ours(tokens, ids, t, context, context_ids).float().cpu()
    del ours
    torch.cuda.empty_cache()

    model = reference_module(folder, "model")
    with torch.device("meta"):
        params = model.Klein9BParams if "9B" in files.variant.name else model.Klein4BParams
        theirs = model.Flux2(params())
    # one tensor at a time: the stored and the converted copy of a large model do not fit together
    with safe_open(str(files.local_transformer), framework="pt") as handle:
        state = {k: handle.get_tensor(k).to(device, dtype) for k in handle.keys()}
    theirs.load_state_dict(state, assign=True)
    theirs.eval()
    with torch.no_grad():
        expected = theirs(tokens, ids, t, context, context_ids, None).float().cpu()
    del theirs, state
    torch.cuda.empty_cache()

    cosine = torch.nn.functional.cosine_similarity(mine.flatten(), expected.flatten(), dim=0).item()
    relative = ((mine - expected).norm() / expected.norm()).item()
    check("transformer matches reference", relative < 1e-5, f"cosine {cosine:.6f} relative error {relative:.5f}")


def compare_autoencoder(files: Flux2Files, folder: Path, device: torch.device) -> None:
    from huggingface_hub import hf_hub_download

    # float64: in float32 the long convolution stack accumulates rounding of the order of 1e-3
    ours = files.autoencoder(device, torch.float32).double()
    module = reference_module(folder, "autoencoder")
    theirs = module.AutoEncoder(module.AutoEncoderParams())
    converted = dict(to_native(k, v) for k, v in load_file(hf_hub_download(VAE_REPO, VAE_FILE)).items())
    missing, unexpected = theirs.load_state_dict(converted, strict=False)
    print(f"  reference autoencoder load: missing {missing[:3]} unexpected {unexpected[:3]}")
    theirs = theirs.to(device).double().eval()
    image = (torch.rand((1, 3, 256, 320), generator=torch.Generator("cpu").manual_seed(1)) * 2 - 1).to(device).double()
    with torch.no_grad():
        mine, expected = ours.encode(image), theirs.encode(image)
        decoded, expected_decoded = ours.decode(mine), theirs.decode(expected)
    encode_error = (mine - expected).abs().max().item()
    decode_error = (decoded - expected_decoded).abs().max().item()
    check("autoencoder encode matches reference", encode_error < 1e-8, f"max diff {encode_error:.2e} shape {tuple(mine.shape)}")
    check("autoencoder decode matches reference", decode_error < 1e-8, f"max diff {decode_error:.2e}")
    # a smooth picture must survive the round trip: this fails if any tensor name was mapped wrongly
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, 256), torch.linspace(-1, 1, 320), indexing="ij")
    picture = torch.stack([xs, ys, (xs * ys).sin()]).unsqueeze(0).to(device).double()
    with torch.no_grad():
        rebuilt = ours.decode(ours.encode(picture)).clamp(-1, 1)
    psnr = 10 * math.log10(4.0 / max(float((rebuilt - picture).pow(2).mean()), 1e-12))
    check("autoencoder round trip", psnr > 30, f"PSNR {psnr:.1f} dB")


def compare_schedule(folder: Path) -> None:
    source = (folder / "sampling.py").read_text()
    namespace = {"math": math, "torch": torch, "Tensor": torch.Tensor}
    for name in ("generalized_time_snr_shift", "compute_empirical_mu", "get_schedule"):
        start = source.index(f"def {name}(")
        end = source.find("\ndef ", start + 10)
        exec(source[start:end], namespace)  # three small pure functions of the reference
    for steps, tokens in ((28, 1024), (50, 4096), (20, 8000)):
        expected = namespace["get_schedule"](steps, tokens)
        mine = sampling.schedule(steps, tokens)
        error = max(abs(a - b) for a, b in zip(expected, mine))
        check(f"schedule {steps} steps / {tokens} tokens", len(expected) == len(mine) and error < 1e-6, f"max diff {error:.1e}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--transformer", type=Path, required=True)
    parser.add_argument("--architecture", default="FLUX.2-Klein-4B")
    args = parser.parse_args()
    files = Flux2Files({"architecture": args.architecture, "model_source": "local_safetensors_or_folder",
                        "local_model_path": str(args.transformer)})
    device = torch.device("cuda")
    compare_schedule(args.reference)
    compare_autoencoder(files, args.reference, device)
    compare_transformer(files, args.reference, device)
    print(f"FAILS: {len(FAILURES)} {FAILURES}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
