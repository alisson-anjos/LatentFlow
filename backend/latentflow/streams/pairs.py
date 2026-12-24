"""What nodes that make a guide out of a clip share: the sharp clip and a changed copy, written side by side and reused."""

from __future__ import annotations

import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from latentflow.streams.base import StreamNode, both
from latentflow.transforms.base import integer, text

SHARP, CHANGED = 8, 10  # x264 quality of the two clips
WORKERS = 4


def pair_params(folder: str, own: tuple = ()) -> tuple:
    """The settings every such node has, with its ``own`` ones before the seed."""
    return (
        text("folder", "Dataset Folder", folder, description="Folder inside workspace/datasets that receives the pairs: the sharp "
             "clips with their captions, and the changed copies in 'guide'. Finished pairs are reused."),
        integer("width", "Scene Width", 2048, 0, 8192, 32, description="Size of the whole scene when the effect is applied. The effect is "
                "measured in pixels, so use the size you generate at. 0 keeps the size of the clip. Portrait clips swap the two sides."),
        integer("height", "Scene Height", 1152, 0, 8192, 32, description="Height of the whole scene for landscape clips. 0 keeps the clip's own size."),
        integer("crop_width", "Crop Width", 0, 0, 8192, 32, description="Cuts a random window of this width out of the scene, at real scale, "
                "so training is cheaper and faces stay small. 0 trains on the whole scene."),
        integer("crop_height", "Crop Height", 0, 0, 8192, 32, description="Height of the window. 0 trains on the whole scene."),
        integer("frames", "Frames", 39, 5, 1000, description="Frames per clip. MiniMax-H3 uses 17n + 5, such as 39 or 56. Shorter clips are skipped."),
        integer("fps", "Frames per Second", 24, 1, 120, description="Frame rate of the pairs. Use the rate of the model."),
        *own,
        integer("seed", "Seed", 42, 0, 2**31 - 1, description="Same seed and settings: same pairs."),
    )


class GuidePairs(StreamNode):
    """A node that pairs each clip with a copy changed by ``change``."""

    adds = "guide"

    def change(self, frames, p, rng: random.Random, device: str):
        """``frames`` (n, h, w, 3), uint8 -> the copy that becomes the guide."""
        raise NotImplementedError

    def check(self, p) -> None:
        """Raises on settings that cannot work."""

    def run(self, streams, p, ctx):
        from latentflow.engine.data_pipeline import probe_video
        from latentflow.engine.media import media_kind

        if bool(p["width"]) != bool(p["height"]) or bool(p["crop_width"]) != bool(p["crop_height"]):
            raise ValueError(f"{self.title}: give both sides, or 0 for both.")
        self.check(p)
        root = self._root(ctx.workspace, str(p["folder"]))
        items, out, short, made = streams["media"], [], 0, 0

        def pair(item):
            if ctx.should_stop():
                raise InterruptedError(f"{self.title}: stopped. Finished pairs are kept.")
            if media_kind(item.path) != "video":
                raise ValueError(f"{self.title}: expected a video, got {item.path.name}")
            _, _, count, rate = probe_video(item.path)
            if (count / rate - item.start) * p["fps"] + 1e-6 < p["frames"]:
                return None
            return self._pair(item, p, root)

        with ThreadPoolExecutor(WORKERS) as pool:
            try:
                for done, (item, pair_made) in enumerate(zip(items, pool.map(pair, items)), start=1):
                    ctx.progress(done, len(items))
                    if pair_made is None:
                        short += 1
                        continue
                    sharp, changed, size, fresh = pair_made
                    made += fresh
                    out.append(replace(item, path=sharp, guides=(changed,), start=0.0, fps=float(p["fps"]), frames=int(p["frames"]), bucket=size,
                                       size=None, ops=(), augment=None, muted=True, audio_path=None, mask=None))
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        if not out:
            raise RuntimeError(f"{self.title}: no clip has {p['frames']} frames at {p['fps']} fps.")
        report = f"{len(out)} pairs in datasets/{root.name} ({made} new)" + (f" | too short: {short}" if short else "")
        return both(out), report

    def _root(self, workspace: Path, name: str) -> Path:
        datasets = (workspace / "datasets").resolve()
        root = (datasets / name.strip()).resolve()
        if not name.strip() or datasets not in root.parents:
            raise ValueError(f"{self.title}: give a folder name inside workspace/datasets.")
        (root / "guide").mkdir(parents=True, exist_ok=True)
        return root

    def _pair(self, item, p, root: Path):
        import numpy as np
        import torch
        from PIL import Image

        from latentflow.engine.data_pipeline import item_size
        from latentflow.engine.video import load_clip, write_video

        scene = (int(p["width"]), int(p["height"])) if p["width"] else item.bucket
        own = item_size(item)
        if p["width"] and own[0] < own[1]:
            scene = scene[::-1]
        scene = scene or tuple(side // 32 * 32 for side in own)
        window = (int(p["crop_width"]), int(p["crop_height"])) if p["crop_width"] else scene
        if window[0] > scene[0] or window[1] > scene[1]:
            window = window[::-1]
        if window[0] > scene[0] or window[1] > scene[1]:
            raise ValueError(f"{self.title}: the crop does not fit in a scene of {scene[0]}x{scene[1]}.")
        stat = item.path.stat()
        source = [str(item.path.resolve()), stat.st_size, item.start, repr(item.ops), repr(item.augment)]
        settings = {q.name: p[q.name] for q in self.params if q.name not in PLACE} | {"scene": scene, "window": window}
        key = hashlib.sha1(json.dumps([source, settings], sort_keys=True, default=str).encode()).hexdigest()
        name = f"{item.path.stem}_{key[:8]}"
        sharp, changed = root / f"{name}.mp4", root / "guide" / f"{name}.mp4"
        caption = root / f"{name}.txt"
        if caption.exists():  # written last, so the pair is complete
            if caption.read_text(encoding="utf-8") != item.caption:
                caption.write_text(item.caption, encoding="utf-8")
            return sharp, changed, window, 0
        rng = random.Random(key)
        clip = load_clip(item.path, scene, int(p["frames"]), float(p["fps"]), item.start, item.video_transform())
        frames = torch.from_numpy(np.stack([np.asarray(f.convert("RGB")) for f in clip]))
        copy = self.change(frames, p, rng, "cuda" if torch.cuda.is_available() else "cpu")
        x, y = rng.randint(0, scene[0] - window[0]), rng.randint(0, scene[1] - window[1])
        for target, pixels, quality in ((sharp, frames, SHARP), (changed, copy, CHANGED)):
            part = target.with_suffix(".part.mp4")
            write_video(part, (Image.fromarray(f) for f in pixels[:, y : y + window[1], x : x + window[0]].numpy()), float(p["fps"]), quality)
            part.replace(target)
        caption.write_text(item.caption, encoding="utf-8")
        return sharp, changed, window, 1


PLACE = {"folder", "width", "height", "crop_width", "crop_height"}  # the last four count through the scene and the window
