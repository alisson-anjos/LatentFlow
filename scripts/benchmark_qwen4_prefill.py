"""Measure W4A8 feature extraction without changing model weights or the active Studio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import torch
from latentflow.vlm.features import TransformersFeatures


PROMPTS = [
    "Show the subject from <Picture 1>. Leave the object in <Picture 2> out of the image.",
    "<Subject 1> is the firefighter. <Subject 2> is the chef. Show only <Subject 2> in a close shot.",
    "Use the colors and lighting in <Picture 2> while preserving the composition of <Picture 1>.",
    "Mostre apenas <Subject 1> com iluminação natural. Use <Picture 2> como referência de cenário.",
    "Una persona lee junto a una ventana con luz de invierno. Conserva el encuadre de <Picture 1>.",
    "在自然光下展示第二张参考图中的主体，并保留其外观和纹理。",
    "A close view of wet pavement at twilight. A single blue bicycle rests against a brick wall.",
    "Capture a distant lighthouse as the fog clears. Keep the sky pale and the foreground sharply detailed.",
]


def timed(callback, device):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    states = callback()
    torch.cuda.synchronize(device)
    return states, time.perf_counter() - started, torch.cuda.max_memory_allocated(device)


def fidelity(reference, changed):
    cosines, errors = [], []
    for expected_layer, actual_layer in zip(reference, changed, strict=True):
        for expected, actual in zip(expected_layer, actual_layer, strict=True):
            expected, actual = expected.float(), actual.float()
            cosines.extend(torch.nn.functional.cosine_similarity(expected, actual, dim=-1).tolist())
            error = (expected - actual).square().mean().sqrt() / expected.square().mean().sqrt().clamp_min(1e-8)
            errors.append(float(error))
    return {"minimum_token_cosine": min(cosines), "mean_token_cosine": sum(cosines) / len(cosines),
            "worst_relative_rmse": max(errors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    layers = [0, 12, 23, 33, 39]
    started = time.perf_counter()
    encoder = TransformersFeatures(args.checkpoint, "bf16", device, layers)
    inputs = [encoder.tokenize(prompt, 512)[0] for prompt in PROMPTS]
    load_seconds = time.perf_counter() - started
    encoder.batch_states(inputs[:1], layers)
    report = {"gpu": torch.cuda.get_device_name(device), "torch": torch.__version__, "layers": layers,
              "prompts": len(inputs), "tokens": sum(map(len, inputs)), "load_seconds": load_seconds, "results": {}}
    reference, elapsed, peak = timed(lambda: encoder.batch_states(inputs, layers), device)
    report["results"]["current"] = {"seconds": elapsed, "prompts_per_second": len(inputs) / elapsed,
                                     "peak_gib": peak / 2**30}
    for size in (1, 2, 4):
        def run():
            layers_out = [[] for _ in layers]
            for start in range(0, len(inputs), size):
                states = encoder.prefill_states(inputs[start:start+size], layers, batch_prompts=size > 1)
                for dest, rows in zip(layers_out, states, strict=True):
                    dest.extend(rows)
            return layers_out

        name = f"no_logits_batch_{size}"
        try:
            states, elapsed, peak = timed(run, device)
            comparison = fidelity(reference, states)
            report["results"][name] = {
                "seconds": elapsed, "prompts_per_second": len(inputs) / elapsed,
                "peak_gib": peak / 2**30, **comparison,
                "passes_fidelity": comparison["minimum_token_cosine"] >= 0.995
                                   and comparison["worst_relative_rmse"] <= 0.02,
            }
        except (RuntimeError, ValueError) as exc:
            report["results"][name] = {"error": str(exc)}
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
