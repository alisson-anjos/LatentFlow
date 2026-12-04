#!/usr/bin/env python3
"""Compare safetensors readers in separate processes (run each reader with the same file)."""

import argparse
import hashlib
import json
import resource
import sys
import time

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", choices=("official", "serenity"))
    parser.add_argument("checkpoint")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    if args.reader == "official":
        from safetensors import safe_open

        def open_checkpoint():
            return safe_open(args.checkpoint, framework="pt", device="cpu")
    else:
        from serenity_safetensors import load_file

        def open_checkpoint():
            return load_file(args.checkpoint, device="cpu")

    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    source = open_checkpoint()
    names = sorted(source.keys())
    indexed = time.perf_counter()
    weights = {}
    for name in names:
        tensor = source.get_tensor(name) if args.reader == "official" else source[name]
        # CPU views can remain lazy. On CUDA, measure when all transfers actually finish.
        weights[name] = tensor.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    materialized = time.perf_counter()
    digest = hashlib.sha256()
    size = 0
    for name, tensor in weights.items():
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(memoryview(raw))
        size += raw.nbytes
    checked = time.perf_counter()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({
        "reader": args.reader, "device": str(device), "torch": torch.__version__,
        "tensors": len(names), "bytes": size, "sha256": digest.hexdigest(),
        "index_seconds": indexed - started, "tensor_views_or_gpu_ready_seconds": materialized - started,
        "read_and_verify_seconds": checked - started,
        "peak_process_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }))


if __name__ == "__main__":
    main()
