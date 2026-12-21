"""Real implementations of the dataset stream nodes: filter, bucket planner and video frame extractor.

Each function takes the list of items arriving at a node and returns the items leaving it
plus a short human readable report. Nothing here is estimated: every number comes from
the files themselves (frame counts from a clip's packets).
"""

from __future__ import annotations

import functools
import hashlib
import math
import random
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageOps

from latentflow.engine.dataset_forge import apply_dataset_augment
from latentflow.engine.dataset_stream import IMAGE_EXTS, VIDEO_EXTS
from latentflow.transforms.base import AppliedOp, apply_ops, output_size

Progress = Callable[[int, int], None]  # (done, total), called from the worker thread a node runs in
DATA_STREAM_NODES = ("video_frame_extractor", "dataset_filter", "bucket_planner")


def fit_short_edge(image: Image.Image, lowest: int, highest: int, multiple: int = 1) -> Image.Image:
    """``image`` at its own aspect ratio with the short edge clamped to [lowest, highest], sides on ``multiple``."""
    short = min(image.size)
    scale = lowest / short if short < lowest else highest / short if short > highest else 1.0
    size = tuple(max(multiple, int(round(side * scale / multiple)) * multiple) for side in image.size)
    return image if size == image.size else image.resize(size, Image.Resampling.LANCZOS)


@dataclass(frozen=True)
class Item:
    path: Path
    caption: str = ""
    bucket: tuple[int, int] | None = None  # (width, height)
    frames: int | None = None  # temporal bucket for videos
    fps: float | None = None
    augment: dict[str, Any] | None = None
    size: tuple[int, int] | None = None
    seed: int = 0
    guides: tuple[Path, ...] = ()
    score: float | None = None  # 0-10 from a VLM curator
    ops: tuple[AppliedOp, ...] = ()  # image operations of the graph, applied when rendered
    start: float = 0.0  # seconds skipped at the beginning of a video
    mask: Path | None = None  # loss mask picture; the item's own path means its alpha channel (engine/masks.py)
    stream_tag: str = ""  # routing tag set by dataset_switch (excluded from latent encode cache keys)

    audio_path: Path | None = None
    muted: bool = False

    @property
    def draw_seed(self) -> int:
        """Seed of random operations: stable per file, so a preview shows what training sees."""
        return self.seed or zlib.crc32(str(self.path).encode())

    def operated(self, image: Image.Image) -> Image.Image:
        return apply_ops(image, self.ops, self.draw_seed)

    def video_transform(self, guides: bool = False):
        """One transform per clip. Spatial draws stay aligned while grain varies."""
        from itertools import count
        indices = count()

        def transform(image):
            index = next(indices)
            image = apply_ops(image, self.ops, self.draw_seed, frame=index,
                              time=self.start + index / (self.fps or 24), guides=guides)
            if self.augment:
                image, _ = apply_dataset_augment(image, self.augment, self.size, random.Random(self.draw_seed))
            return image.convert("RGB")
        return transform

    def render_guides(self, short_edges: tuple[int, int] | None = None, multiple: int = 1) -> list[Image.Image]:
        """Reference images treated exactly like the target (same augmentation draw and bucket).

        ``short_edges`` (lowest, highest): for models that take references at their own shape instead, each keeps
        its aspect ratio and is scaled so its short edge falls in that range; the augmentation is not applied."""
        shared = tuple(op for op in self.ops if op.guides)
        if short_edges is None:
            return [replace(self, path=path, guides=(), ops=shared, seed=self.draw_seed).render()[0] for path in self.guides]
        own = [replace(self, path=path, guides=(), ops=shared, seed=self.draw_seed, augment=None, size=None, bucket=None)
               for path in self.guides]
        return [fit_short_edge(item.render()[0], *short_edges, multiple) for item in own]

    def augmented(self, params: dict[str, Any], size: tuple[int, int] | None,
                  rng: random.Random | None = None) -> "Item":
        source = rng or random
        dropped = source.random() < float(params.get("caption_dropout", 0.0) or 0.0)
        return replace(self, augment=params, size=size, seed=source.randrange(1, 2**31), caption="" if dropped else self.caption)

    def render(self) -> tuple[Image.Image, list[str]]:
        """The image as the graph defines it: bucket fit and augmentation applied."""
        with Image.open(self.path) as source:
            has_alpha = "A" in source.getbands() or "transparency" in source.info
            image = source.convert("RGBA" if has_alpha else "RGB")
        image = self.operated(image)
        applied: list[str] = [op.name for op in self.ops]
        if self.augment is not None:
            image, applied = apply_dataset_augment(image, self.augment, target_size=self.size, rng=random.Random(self.seed))
        target = self.bucket
        if target and image.size != target:
            image = ImageOps.fit(image, target, method=Image.Resampling.LANCZOS)
        return image, applied


def items_from_files(files: list[Path]) -> list[Item]:
    out = []
    for f in files:
        sidecar = f.with_suffix(".txt")
        caption = sidecar.read_text(encoding="utf-8", errors="ignore").strip() if sidecar.exists() else ""
        out.append(Item(path=f, caption=caption))
    return out


def _open_video(path: Path):
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("Video decoding needs PyAV: pip install av") from exc
    return av.open(str(path))


def probe_video(path: Path) -> tuple[int, int, int, float]:
    """(width, height, frame_count, fps) of a clip. The frames are counted from its packets (one per frame), which
    reads the file without decoding it: a 4K clip takes a fraction of the time decoding it took. A clip whose
    packets cannot be read is decoded. The answer is kept per file (path, size, modification time), so the several
    steps that ask for it (buckets, sizing, the model) measure a clip once."""
    path = Path(path)
    st = path.stat()
    return _probe_video(str(path), st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize=16384)
def _probe_video(path: str, size: int, mtime_ns: int) -> tuple[int, int, int, float]:
    with _open_video(Path(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or 0) or 24.0
        width, height = stream.codec_context.width, stream.codec_context.height
        try:
            count = sum(1 for packet in container.demux(stream) if packet.size)
        except Exception:
            count = 0
    if not count:
        with _open_video(Path(path)) as container:
            count = sum(1 for _ in container.decode(container.streams.video[0]))
    return width, height, count, fps


def video_window(item: Item) -> tuple[int, float]:
    _, _, count, source_rate = probe_video(item.path)
    rate = item.fps or source_rate
    available = int(max(0, count / source_rate - item.start) * rate + 1e-6)
    return min(item.frames or available, available), rate


def item_size(item: "Item") -> tuple[int, int]:
    """Size of an item after its operations."""
    return output_size(*media_size(item.path), item.ops)


def media_size(path: Path) -> tuple[int, int]:
    if path.suffix.lower() in IMAGE_EXTS:
        with Image.open(path) as im:
            return im.size
    with _open_video(path) as container:
        ctx = container.streams.video[0].codec_context
        return ctx.width, ctx.height


# --- perceptual helpers -------------------------------------------------------

def difference_hash(image: Image.Image) -> int:
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _signature(image: Image.Image) -> tuple[int, np.ndarray]:
    return difference_hash(image), np.asarray(image.convert("RGB").resize((8, 8)), dtype=np.float32)


def _is_duplicate(sig: tuple[int, np.ndarray], seen: list[tuple[int, np.ndarray]]) -> bool:
    # Hash and colour must both agree, otherwise flat images of different colours would collide.
    return any(bin(sig[0] ^ h).count("1") <= 4 and float(np.abs(sig[1] - rgb).mean()) < 6.0 for h, rgb in seen)


def sharpness(image: Image.Image) -> float:
    """Variance of the Laplacian on a 256px grayscale copy."""
    gray = image.convert("L")
    gray.thumbnail((256, 256))
    a = np.asarray(gray, dtype=np.float32)
    if min(a.shape) < 3:
        return 0.0
    lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
    return float(lap.var())


def representative_frame(path: Path) -> Image.Image:
    if path.suffix.lower() in IMAGE_EXTS:
        with Image.open(path) as im:
            return im.convert("RGB")
    with _open_video(path) as container:
        for frame in container.decode(video=0):
            return frame.to_image()
    raise RuntimeError(f"No decodable frame in {path.name}")


# --- dataset filter -------------------------------------------------------------

def filter_items(items: list[Item], params: dict[str, Any], progress: Progress | None = None) -> tuple[list[Item], str]:
    min_side = int(params.get("min_resolution", 512))
    dedup = bool(params.get("deduplicate", True))
    kept: list[Item] = []
    seen: list[tuple[int, np.ndarray]] = []
    small = dupes = broken = 0
    for position, item in enumerate(items, start=1):
        if progress is not None:
            progress(position, len(items))
        try:
            if min(item_size(item)) < min_side:
                small += 1
                continue
            if dedup:
                if item.path.suffix.lower() in VIDEO_EXTS:
                    from latentflow.engine.video import sample_frames
                    strip = Image.new("RGB", (96, 32))
                    for i, frame in enumerate(sample_frames(item, 3)):
                        strip.paste(frame.resize((32, 32)), (32 * i, 0))
                    sig = _signature(strip)
                else:
                    sig = _signature(representative_frame(item.path))
                if _is_duplicate(sig, seen):
                    dupes += 1
                    continue
                seen.append(sig)
        except RuntimeError:
            raise
        except Exception:
            broken += 1
            continue
        kept.append(item)
    return kept, f"kept {len(kept)}/{len(items)} (below {min_side}px: {small}, duplicates: {dupes}, unreadable: {broken})"


# --- bucket planner -------------------------------------------------------------

def _int_list(raw: Any, default: list[int]) -> list[int]:
    values = sorted({int(float(v)) for v in str(raw or "").replace(";", ",").split(",") if v.strip()})
    return values or default


def _base_list(raw: Any, default: list[int]) -> list[int]:
    """Bucket areas from a list such as "512, 768, 1024" or "512x512;1024x1024;768": a side is the side of a square
    area, WxH the side of the square of the same area (1344x768 -> 1015). The aspect of each bucket still follows the
    picture."""
    values: set[int] = set()
    for token in str(raw or "").replace(";", ",").split(","):
        token = token.strip().lower().replace("×", "x").replace(" ", "")
        if not token:
            continue
        try:
            if "x" in token:
                width, height = (int(float(part)) for part in token.split("x", 1))
                values.add(math.isqrt(width * height))
            else:
                values.add(int(float(token)))
        except ValueError:
            raise ValueError(f"Target Area Resolutions: '{token}' is not a size; write 512, 768 or 512x512.") from None
    values = {v for v in values if v > 0}
    return sorted(values) or default


def resolution_buckets(base: int, step: int, min_side: int, max_side: int, max_aspect: float) -> list[tuple[int, int]]:
    out = set()
    for width in range(math.ceil(min_side / step) * step, max_side + 1, step):
        height = min(max_side, (base * base // width) // step * step)
        if height >= min_side and max(width / height, height / width) <= max_aspect + 1e-9:
            out.add((width, height))
    return sorted(out)


def plan_buckets(items: list[Item], params: dict[str, Any], progress: Progress | None = None) -> tuple[list[Item], str]:
    spatial = bool(params.get("enable_resolution_buckets", True))
    temporal = bool(params.get("enable_temporal_buckets", False))
    bases = _base_list(params.get("target_resolutions"), [512, 768, 1024])
    every_scale = bool(params.get("multi_scale", False))
    every_length = bool(params.get("multi_length", False))
    step = int(params.get("bucket_step", 32))
    min_side = int(params.get("min_bucket_reso", 256))
    max_side = int(params.get("max_bucket_reso", 1536))
    max_aspect = float(params.get("max_aspect_ratio", 2.0))
    no_upscale = bool(params.get("no_upscale", True))
    frame_buckets = _int_list(params.get("frame_buckets"), [1, 17, 33, 49, 81])
    fps_buckets = _int_list(params.get("fps_buckets"), [16, 24])

    out: list[Item] = []
    counts: dict[str, int] = {}
    skipped = 0
    for position, item in enumerate(items, start=1):
        if progress is not None:
            progress(position, len(items))
        is_video = item.path.suffix.lower() in VIDEO_EXTS
        changes: dict[str, Any] = {}
        buckets: list[tuple[int, int] | None] = [None]
        if spatial:
            width, height = item_size(item)
            fitting = [b for b in bases if not no_upscale or b * b <= width * height]
            # without upscaling, an image smaller than every base gets a bucket of its own area
            chosen = (fitting if every_scale else [max(fitting)]) if fitting else [
                math.isqrt(width * height) if no_upscale else min(bases)]
            aspect = math.log(width / height)
            buckets = []
            for base in chosen:
                candidates = resolution_buckets(base, step, min_side, max_side, max_aspect)
                if no_upscale:
                    candidates = [c for c in candidates if c[0] <= width and c[1] <= height]
                if candidates:  # closest aspect first, then the largest area
                    bucket = min(candidates, key=lambda c: (round(abs(math.log(c[0] / c[1]) - aspect), 3), -c[0] * c[1]))
                    if bucket not in buckets:
                        buckets.append(bucket)
            if not buckets:
                skipped += 1
                continue
        if temporal and is_video:
            count, fps = video_window(item)
            target_fps = min(fps_buckets, key=lambda f: abs(f - fps))
            available = int(count / fps * target_fps + 1e-6)
            usable = [n for n in frame_buckets if n <= available]
            if not usable:
                skipped += 1
                continue
            lengths = usable if every_length else [max(usable)]

        else:
            lengths = [None]
        # one sample per scale and length with Train at Every Resolution / Frame Count, otherwise one
        for bucket in buckets:
            for frames in lengths:
                if frames:
                    mode = params.get("temporal_crop_mode", "random_window")
                    rate = frames * fps / count if mode == "uniform_stride" else float(target_fps)
                    offset = random.Random(item.draw_seed).randint(0, available - frames) if mode == "random_window" else 0
                    changes.update(fps=rate, start=item.start + offset / target_fps)
                new = replace(item, **changes, **({"bucket": bucket} if bucket else {}),
                              **({"frames": frames} if frames else {}))
                out.append(new)
                key = f"{new.bucket[0]}x{new.bucket[1]}" if new.bucket else "original"
                if new.frames:
                    key += f"x{new.frames}f"
                counts[key] = counts.get(key, 0) + 1
    summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "no buckets"
    return out, f"{summary}" + (f" | skipped (too small or short): {skipped}" if skipped else "")


# --- video frame extractor ------------------------------------------------------

def _select_indices(frames: list[Image.Image], fps: float, params: dict[str, Any]) -> list[int]:
    mode = str(params.get("extraction_mode", "sharpest_keyframes"))
    limit = max(1, int(params.get("max_frames_per_video", 8)))
    total = len(frames)
    if mode == "every_n_frames":
        picked = list(range(0, total, max(1, int(params.get("frame_interval", 16)))))
    elif mode == "fixed_fps":
        stride = max(1.0, fps / max(0.1, float(params.get("extract_fps", 1.0))))
        picked = sorted({int(i * stride) for i in range(int(math.ceil(total / stride))) if int(i * stride) < total})
    elif mode == "scene_change_detect":
        threshold = float(params.get("scene_threshold", 0.35))
        picked, previous = [0], None
        for i, frame in enumerate(frames):
            current = np.asarray(frame.convert("RGB").resize((32, 32)), dtype=np.float32) / 255.0
            if previous is not None and float(np.abs(current - previous).mean()) > threshold:
                picked.append(i)
            previous = current
    elif mode == "first_middle_last":
        picked = sorted({0, total // 2, total - 1})
    else:  # sharpest_keyframes: the sharpest frame of each of `limit` equal segments
        edges = np.linspace(0, total, min(limit, total) + 1).astype(int)
        picked = [max(range(a, b), key=lambda i: sharpness(frames[i])) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    return picked


def extract_frames(items: list[Item], params: dict[str, Any], out_root: Path,
                   progress: Progress | None = None) -> tuple[list[Item], str]:
    limit = max(1, int(params.get("max_frames_per_video", 8)))
    drop_blurry = bool(params.get("drop_blurry_frames", True))
    dedup = bool(params.get("dedup_similar_frames", True))
    out: list[Item] = []
    videos = written = 0
    for position, item in enumerate(items, start=1):
        if progress is not None:
            progress(position, len(items))
        if item.path.suffix.lower() not in VIDEO_EXTS:
            out.append(item)
            continue
        videos += 1
        from latentflow.engine.video import iter_item
        _, fps = video_window(item)
        frames = list(iter_item(item))
        if not frames:
            continue
        picked = _select_indices(frames, fps, params)
        if drop_blurry and len(picked) > 1:
            scores = {i: sharpness(frames[i]) for i in picked}
            floor = 0.35 * float(np.median(list(scores.values())))
            picked = [i for i in picked if scores[i] >= floor]
        seen: list[tuple[int, np.ndarray]] = []
        key = hashlib.sha1(f"{item.path.resolve()}|{item!r}|{item.path.stat().st_mtime_ns}|{sorted(params.items())}".encode()).hexdigest()[:10]
        folder = out_root / f"{item.path.stem}_{key}"
        folder.mkdir(parents=True, exist_ok=True)
        taken = 0
        for i in picked:
            if taken >= limit:
                break
            if dedup:
                sig = _signature(frames[i])
                if _is_duplicate(sig, seen):
                    continue
                seen.append(sig)
            target = folder / f"{item.path.stem}_f{i:05d}.png"
            frames[i].save(target)
            if item.caption:
                target.with_suffix(".txt").write_text(item.caption + "\n", encoding="utf-8")
            out.append(Item(path=target, caption=item.caption))
            taken += 1
            written += 1
    return out, f"{written} frames from {videos} video(s) -> {out_root}"


def run_data_node(node_type: str, items: list[Item], params: dict[str, Any], frames_dir: Path,
                  progress: Progress | None = None) -> tuple[list[Item], str]:
    """`progress(done, total)` is called once per item, from the thread the node runs in."""
    if node_type == "dataset_filter":
        return filter_items(items, params, progress)
    if node_type == "bucket_planner":
        return plan_buckets(items, params, progress)
    if node_type == "video_frame_extractor":
        return extract_frames(items, params, frames_dir, progress)
    raise ValueError(f"Not a data stream node: {node_type}")
