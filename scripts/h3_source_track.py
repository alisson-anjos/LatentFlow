"""Prepare one source-only H3 track in an environment with OWLv2 and V-JEPA 2."""

import argparse
import importlib.util
from pathlib import Path

import av
from safetensors.torch import save_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("object_query")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".safetensors":
        parser.error("Choose a new .safetensors output path")
    path = Path(__file__).resolve().parents[1] / "backend/latentflow/training/h3_vjepa2_where.py"
    spec = importlib.util.spec_from_file_location("h3_where", path)
    where = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(where)
    with av.open(str(args.source)) as clip:
        if abs(float(clip.streams.video[0].average_rate or 0) - 24) > 0.01:
            parser.error("Use a pre-cut 24 fps source clip")
        frames = [frame.to_image() for frame in clip.decode(video=0)]
    count = len(frames)
    if count < 5 or (count - 5) % 17 or any(side % 32 for side in frames[0].size):
        parser.error("Expected 17n + 5 frames and dimensions divisible by 32")
    grid = (where.latent_of(count - 1) + 1, frames[0].height // 32, frames[0].width // 32)
    boxes, scores = where.detect_owlv2_latent_grid(frames, args.object_query, grid, threshold=0.18)
    features = where.extract_vjepa2_features(frames)
    visible, _, stats = where.fuse_owlv2_vjepa2_where_map(boxes, scores, features, grid, count)
    if not visible.any():
        parser.error("Empty track. Review the object query and source clip")
    aligned = where.align_to_h3_grid(features, grid, count)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save_file({"features": aligned.contiguous(), "visibility": visible.contiguous()}, str(args.output))
    print(stats)


if __name__ == "__main__":
    main()
