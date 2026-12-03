"""Cutting videos by time. The file is not re-encoded: the trim is applied when frames are read."""

from __future__ import annotations

from dataclasses import replace

from latentflow.streams.base import StreamNode, both, stream_node
from latentflow.transforms.base import integer, number


@stream_node
class Trim(StreamNode):
    name, title = "video_trim", "Video Trim / FPS"
    description = "Selects the part of each video used for training and its frame rate."
    category = "Dataset"
    icon = "scissors"
    params = (number("start", "Start (s)", 0.0, 0.0, 36_000.0, 0.1), number("duration", "Duration (s)", 3.0, 0.1, 3600.0, 0.1),
              integer("fps", "Frames per second", 16, 1, 120))

    def run(self, streams, p, ctx):
        from latentflow.engine.data_pipeline import probe_video  # the engine imports this registry's users
        from latentflow.engine.media import media_kind

        out, short = [], 0
        for item in streams["media"]:
            if media_kind(item.path) != "video":
                out.append(item)
                continue
            _, _, count, source_fps = probe_video(item.path)
            available = count / source_fps - float(p["start"])
            wanted = int(min(float(p["duration"]), available) * p["fps"] + 1e-6)
            if wanted < 1:
                short += 1
                continue
            # video models read 8n + 1 frames
            out.append(replace(item, start=float(p["start"]), fps=float(p["fps"]), frames=(wanted - 1) // 8 * 8 + 1))
        if not out:
            raise RuntimeError("Video Trim: every video is shorter than the requested start.")
        frames = sorted({i.frames for i in out if i.frames})
        return both(out), f"{len(out)} items | frames {frames}" + (f" | too short: {short}" if short else "")
