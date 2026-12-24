"""Cutting videos by time. The file is not re-encoded: the trim is applied when frames are read."""

from __future__ import annotations

from dataclasses import replace

from latentflow.streams.base import StreamNode, both, stream_node
from latentflow.transforms.base import integer, number, flag, text


@stream_node
class Trim(StreamNode):
    name, title = "video_trim", "Video Trim / FPS"
    description = "Selects the part of each video used for training and its frame rate."
    category = "Dataset"
    icon = "scissors"
    params = (number("start", "Start (s)", 0.0, 0.0, 36_000.0, 0.1), number("duration", "Duration (s)", 3.0, 0.1, 3600.0, 0.1),
              integer("fps", "Frames per second", 16, 1, 120))

    def run(self, streams, p, ctx):
        from latentflow.engine.data_pipeline import video_window  # the engine imports this registry's users
        from latentflow.engine.media import media_kind

        out, short = [], 0
        for item in streams["media"]:
            if media_kind(item.path) != "video":
                out.append(item)
                continue
            count, source_fps = video_window(item)
            available = count / source_fps - float(p["start"])
            wanted = int(min(float(p["duration"]), available) * p["fps"] + 1e-6)
            if wanted < 1:
                short += 1
                continue
            # video models read 8n + 1 frames
            out.append(replace(item, start=item.start + float(p["start"]), fps=float(p["fps"]), frames=(wanted - 1) // 8 * 8 + 1))
        if not out:
            raise RuntimeError("Video Trim: every video is shorter than the requested start.")
        frames = sorted({i.frames for i in out if i.frames})
        return both(out), f"{len(out)} items | frames {frames}" + (f" | too short: {short}" if short else "")


def _clips(streams):
    from latentflow.engine.data_pipeline import video_window
    from latentflow.engine.media import media_kind

    for item in streams["media"]:
        if media_kind(item.path) != "video":
            raise ValueError(f"Expected a video: {item.path.name}")
        count, fps = video_window(item)
        if count:
            yield item, count, fps


def _result(items):
    return both(items), f"{len(items)} clips"


def _differences(item):
    import numpy as np
    from latentflow.engine.video import iter_item
    previous = None
    for frame in iter_item(item):
        current = np.asarray(frame.resize((32, 32)), dtype=np.float32)
        delta = 0 if previous is None else float(np.abs(current - previous).mean()) / 255
        yield frame, delta
        previous = current


@stream_node
class SceneSplit(StreamNode):
    name, title = "video_scene_split", "Video Scene Split"
    description = "Split on visual cuts without copying the source video."
    params = (number("threshold", "Cut threshold", .3, .01, 1, .01),
              integer("minimum", "Minimum frames", 5, 1, 10000))

    def run(self, streams, p, ctx):
        out = []
        for item, count, fps in _clips(streams):
            cuts = [i for i, (_, delta) in enumerate(_differences(item)) if i and delta >= p["threshold"]]
            for a, b in zip([0, *cuts], [*cuts, count]):
                if b - a >= p["minimum"]:
                    out.append(replace(item, start=item.start + a / fps, frames=b-a, fps=fps))
        return _result(out)


@stream_node
class MotionFilter(StreamNode):
    name, title = "video_motion_filter", "Video Motion Filter"
    description = "Filter by mean frame difference, sharpness and temporal duplicates."

    params = (number("motion", "Minimum motion", .01, 0, 1, .001),
              number("sharpness", "Minimum sharpness", 0, 0, 100000, 1),
              flag("dedup", "Remove duplicate clips", True))

    def run(self, streams, p, ctx):
        from latentflow.engine.data_pipeline import sharpness
        out, seen = [], set()
        for item, count, fps in _clips(streams):
            movement = detail = 0
            signature = []
            indices = {round(i * (count - 1) / 7) for i in range(8)}
            for i, (frame, delta) in enumerate(_differences(item)):
                movement += delta
                detail += sharpness(frame)
                if i in indices:
                    signature.append(bytes(c // 16 for c in frame.resize((8, 8)).tobytes()))
            key = (round(count / fps, 2), *signature)
            if movement / max(1, count - 1) < p["motion"] or detail / count < p["sharpness"]:
                continue
            if p["dedup"] and key in seen:
                continue
            seen.add(key)
            out.append(item)
        return _result(out)


@stream_node
class TemporalAugment(StreamNode):
    name, title = "video_temporal_augment", "Temporal Augmentation"
    description = "Sample repeatable random windows with synchronized audio."
    params = (number("seconds", "Duration (s)", 2, .1, 3600, .1),
              integer("variants", "Windows per clip", 2, 1, 32),
              integer("seed", "Seed", 42, 0, 2147483647))

    def run(self, streams, p, ctx):
        import random
        out = []
        for item, count, fps in _clips(streams):
            length = min(count, max(1, round(fps * p["seconds"])))
            rng = random.Random(item.draw_seed + p["seed"])
            slots = count - length + 1
            for index in rng.sample(range(slots), min(p["variants"], slots)):
                out.append(replace(item, start=item.start + index / fps, frames=length, fps=fps))
        return _result(out)


@stream_node
class AudioOps(StreamNode):
    name, title = "video_audio_ops", "Video Audio"
    description = "Replace, strip or normalize audio and skip silent supervision."
    params = (flag("strip", "Strip audio"), text("audio", "Replacement audio path"),
              flag("normalize", "Normalize loudness"), number("lufs", "LUFS", -16, -50, -5, .5),
              number("silence", "Silence threshold (dBFS)", -60, -100, 0, 1))

    def run(self, streams, p, ctx):
        from pathlib import Path
        import subprocess
        from latentflow.engine.audio import load_audio
        out = []
        for item, count, fps in _clips(streams):
            source = Path(p["audio"]).expanduser().resolve() if p["audio"] else item.audio_path or item.path
            if not source.is_file():
                raise FileNotFoundError(source)
            wave = None if p["strip"] else load_audio(source, 16000, item.start, count / fps)
            silent = wave is None or wave.square().mean().sqrt().item() <= 10 ** (p["silence"] / 20)
            if not silent and p["normalize"]:
                folder = ctx.folder(self.name, repr((source, source.stat().st_mtime_ns, p["lufs"])))
                target = folder / "normalized.wav"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-vn", "-af",
                                f"loudnorm=I={float(p['lufs'])}:TP=-1.5:LRA=11", "-ar", "48000", str(target)], check=True)
                source = target
            out.append(replace(item, audio_path=source if source != item.path else None, muted=silent))
        return _result(out)


@stream_node
class ReferenceBuilder(StreamNode):
    name, title = "video_ref_builder", "Video References"
    adds = "reference"
    description = "Attach a picture outside the clip, endpoint anchors or an audio excerpt."
    params = (flag("outside", "Outside reference", True), flag("anchors", "Endpoint pictures"),
              flag("voice", "Audio reference"), number("seconds", "Duration (s)", 3, .1, 60, .1))

    def run(self, streams, p, ctx):
        import subprocess
        from latentflow.engine.video import iter_frames, probe_video

        out = []
        for item, count, fps in _clips(streams):
            _, _, total, rate = probe_video(item.path)
            folder = ctx.folder(self.name, repr((item, p, item.path.stat().st_mtime_ns)))
            guides = list(item.guides)
            times = {}
            if p["outside"]:
                end = item.start + count / fps
                if item.start >= 1 / rate:
                    times["ref_1"] = 0
                elif end <= (total - 1) / rate:
                    times["ref_1"] = (total - 1) / rate
                else:
                    raise ValueError("No outside frame. Trim or split the video first.")
            if p["anchors"]:
                times.update(first=item.start, last=item.start + (count - 1) / fps)
            for name, time in times.items():
                target = folder / f"{name}.png"
                next(iter_frames(item.path, None, 1, rate, time, None)).save(target)
                guides.append(target)
            if p["voice"] and not item.muted:
                target = folder / "voice.wav"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(item.start), "-i",
                                str(item.audio_path or item.path), "-t", str(min(p["seconds"], count / fps)),
                                "-vn", str(target)], check=True)
                guides.append(target)
            out.append(replace(item, guides=tuple(guides)))
        return _result(out)


@stream_node
class TrackCrop(StreamNode):
    name, title = "video_subject_track_crop", "Face Tracking Crop"
    description = "Follow a face with a smoothed crop shared with aligned guides."
    params = (integer("width", "Width", 576, 16, 8192), integer("height", "Height", 1024, 16, 8192),
              number("alpha", "Tracking response", .25, .01, 1, .01))

    def run(self, streams, p, ctx):
        from latentflow.transforms.faces import find_face
        from latentflow.transforms.base import AppliedOp
        from latentflow.engine.video import iter_frames
        out = []
        for item, count, fps in _clips(streams):
            boxes = []
            center = None
            for frame in iter_frames(item.path, None, count, fps, item.start, item.operated):
                width, height = frame.size
                face = find_face(frame, .6)
                if face:
                    goal = ((face[0]+face[2])/2, (face[1]+face[3])/2)
                    center = goal if center is None else tuple(a + p["alpha"] * (b-a) for a,b in zip(center, goal))
                x, y = center or (width/2, height/2)
                scale = min(width/p["width"], height/p["height"])
                w, h = p["width"]*scale, p["height"]*scale
                x, y = min(max(x-w/2, 0), width-w), min(max(y-h/2, 0), height-h)
                boxes.append((x/width, y/height, (x+w)/width, (y+h)/height))
            op = AppliedOp.of("image_crop_face", dict(box=boxes[0], timeline=boxes, origin=item.start, rate=fps))
            out.append(replace(item, ops=(*item.ops, op), bucket=(p["width"], p["height"]), fps=fps))
        return _result(out)
